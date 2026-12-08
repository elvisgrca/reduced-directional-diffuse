"""Cell-centered finite-volume DA and RDD in three dimensions."""
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import LinearOperator, cg, spsolve

from .boundary import boundary_factor
from .rdd_2d import _check_model, _layer_properties


def directional_cell_averages(j_inc, mua, musp, dz, n):
    """Exact cell averages of the forward and backward directional
    components along z, with internal reflection at both faces, Eq. (11).

    Returns the per-cell directional fluence and the directional power
    leaving through the top and bottom faces.
    """
    tau_cell = (mua + musp) * dz
    tau_total = float(tau_cell.sum())
    r0 = ((n - 1) / (n + 1)) ** 2
    b_plus_0 = j_inc / (1 - r0**2 * np.exp(-2 * tau_total))
    directional = np.zeros((*j_inc.shape, dz.size))
    tau_left = 0.0
    for k, tau in enumerate(tau_cell):
        b_plus = b_plus_0 * np.exp(-tau_left) * (-np.expm1(-tau) / tau)
        b_minus = (r0 * b_plus_0 * np.exp(-2 * tau_total + tau_left)
                   * (np.expm1(tau) / tau))
        directional[..., k] = b_plus + b_minus
        tau_left += tau
    top = (1 - r0) * r0 * b_plus_0 * np.exp(-2 * tau_total)
    bottom = (1 - r0) * b_plus_0 * np.exp(-tau_total)
    return directional, top, bottom


def solve_3d(mua, musp, width, depth, nx, ny, nz, source_radius, model,
             n=1.0, layers=None):
    """Square domain of side `width` and thickness `depth` (mm) with a
    centered circular top-hat source of radius `source_radius`.

    Uniform grid and a direct sparse solver. Pass `layers` (list of dicts
    with `thickness`, `mua`, `musp`) for a layered medium; `mua` and `musp`
    are then ignored. Returns R, T, A, L and the total fluence.
    """
    _check_model(model)
    if min(width, depth, source_radius) <= 0:
        raise ValueError("invalid geometry")
    dx, dy, dz = width / nx, width / ny, depth / nz
    x = (np.arange(nx) + 0.5) * dx - width / 2
    y = (np.arange(ny) + 0.5) * dy - width / 2
    z = (np.arange(nz) + 0.5) * dz
    if layers is None:
        if min(mua, musp) < 0:
            raise ValueError("invalid optical properties")
        mua_z, musp_z = np.full(nz, mua), np.full(nz, musp)
    else:
        if not np.isclose(sum(l["thickness"] for l in layers), depth):
            raise ValueError("layer thicknesses must sum to depth")
        mua_z, musp_z = _layer_properties(layers, z)
    j_inc = ((x[:, None] ** 2 + y[None, :] ** 2)
             <= source_radius**2).astype(float)
    p_inc = float(j_inc.sum() * dx * dy)
    diffusivity = 1 / (3 * (mua_z + musp_z))
    factor = boundary_factor(n)

    if model == "rdd":
        directional, top, bottom = directional_cell_averages(
            j_inc, mua_z, musp_z, np.full(nz, dz), n)
    else:
        directional = np.zeros((nx, ny, nz))
        top = bottom = np.zeros_like(j_inc)
    volume_source = musp_z[None, None, :] * directional

    size = nx * ny * nz
    matrix = lil_matrix((size, size))
    rhs = np.zeros(size)
    cell_volume = dx * dy * dz
    spacings = (dx, dy, dz)
    face_areas = (dy * dz, dx * dz, dx * dy)
    gx = 1 / (2 * factor + dx / (2 * diffusivity))
    gy = 1 / (2 * factor + dy / (2 * diffusivity))
    gz_top = 1 / (2 * factor + dz / (2 * diffusivity[0]))
    gz_bottom = 1 / (2 * factor + dz / (2 * diffusivity[-1]))
    r_eff = (factor - 1) / (factor + 1)
    robin_source = 2 * factor * gz_top * 2 * j_inc / (1 + r_eff)

    def idx(i, j, k):
        return (i * ny + j) * nz + k

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                row = idx(i, j, k)
                matrix[row, row] = mua_z[k] * cell_volume
                rhs[row] = volume_source[i, j, k] * cell_volume
                for axis, (di, dj, dk) in enumerate((
                    (-1, 0, 0), (1, 0, 0), (0, -1, 0),
                    (0, 1, 0), (0, 0, -1), (0, 0, 1),
                )):
                    ni, nj, nk = i + di, j + dj, k + dk
                    area = face_areas[axis // 2]
                    if 0 <= ni < nx and 0 <= nj < ny and 0 <= nk < nz:
                        if dk:
                            conductance = area / (
                                dz / (2 * diffusivity[k])
                                + dz / (2 * diffusivity[nk]))
                        else:
                            conductance = (diffusivity[k] * area
                                           / spacings[axis // 2])
                        matrix[row, row] += conductance
                        matrix[row, idx(ni, nj, nk)] -= conductance
                    else:
                        boundary_g = (gx[k] if di else gy[k] if dj
                                      else gz_top if dk == -1 else gz_bottom)
                        matrix[row, row] += boundary_g * area
                        if model == "da" and dk == -1 and j_inc[i, j]:
                            rhs[row] += robin_source[i, j] * area

    phi = spsolve(matrix.tocsr(), rhs).reshape(nx, ny, nz)
    q_top = gz_top * phi[:, :, 0]
    if model == "da":
        reflection = np.sum((q_top - robin_source + j_inc) * dx * dy) / p_inc
    else:
        reflection = np.sum((q_top + top) * dx * dy) / p_inc
    transmission = np.sum(
        (gz_bottom * phi[:, :, -1] + bottom) * dx * dy) / p_inc
    lateral = (
        np.sum(gx[None, :] * (phi[0, :, :] + phi[-1, :, :]) * dy * dz)
        + np.sum(gy[None, :] * (phi[:, 0, :] + phi[:, -1, :]) * dx * dz)
    ) / p_inc
    absorption = np.sum(mua_z[None, None, :] * (phi + directional)
                        ) * cell_volume / p_inc
    result = {"R": float(reflection), "T": float(transmission),
              "A": float(absorption), "L": float(lateral),
              "fluence": phi + directional}
    result["closure_error"] = (result["R"] + result["T"] + result["A"]
                               + result["L"] - 1)
    return result


def solve_3d_quarter(layers, z_edges, half_width, nxy, source_radius, model,
                     n=1.4, rtol=1e-9):
    """One quarter of a square domain of side 2*`half_width` (mm), with
    mirror (zero normal current) faces at x = 0 and y = 0.

    `z_edges` gives a nonuniform depth grid (mm); `layers` is a list of dicts
    with `thickness`, `mua`, `musp`. The sparse system is solved with a
    Jacobi-preconditioned conjugate-gradient method. Returns R, T, A, L for
    the full domain, the total fluence on the quarter grid, and the x and z
    cell centers.
    """
    _check_model(model)
    x_edges = np.linspace(0, half_width, nxy + 1)
    x = (x_edges[:-1] + x_edges[1:]) / 2
    z = (z_edges[:-1] + z_edges[1:]) / 2
    dx = float(x_edges[1] - x_edges[0])
    dz = np.diff(z_edges)
    nz = z.size
    mua, musp = _layer_properties(layers, z)
    diffusivity = 1 / (3 * (mua + musp))
    j_inc = (x[:, None] ** 2 + x[None, :] ** 2 <= source_radius**2
             ).astype(float)
    p_inc = float(j_inc.sum() * dx * dx)
    factor = boundary_factor(n)

    if model == "rdd":
        directional, top, bottom = directional_cell_averages(
            j_inc, mua, musp, dz, n)
    else:
        directional = np.zeros((nxy, nxy, nz))
        top = bottom = np.zeros_like(j_inc)
    volume_source = musp[None, None, :] * directional

    size = nxy * nxy * nz
    matrix = lil_matrix((size, size))
    rhs = np.zeros(size)
    gx = 1 / (2 * factor + dx / (2 * diffusivity))
    gz_top = 1 / (2 * factor + dz[0] / (2 * diffusivity[0]))
    gz_bottom = 1 / (2 * factor + dz[-1] / (2 * diffusivity[-1]))
    r_eff = (factor - 1) / (factor + 1)
    robin_source = 2 * factor * gz_top * 2 * j_inc / (1 + r_eff)

    def idx(i, j, k):
        return (i * nxy + j) * nz + k

    for i in range(nxy):
        for j in range(nxy):
            for k in range(nz):
                row = idx(i, j, k)
                volume = dx * dx * dz[k]
                matrix[row, row] = mua[k] * volume
                rhs[row] = volume_source[i, j, k] * volume
                for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < nxy and 0 <= nj < nxy:
                        conductance = diffusivity[k] * dz[k]
                        matrix[row, row] += conductance
                        matrix[row, idx(ni, nj, k)] -= conductance
                    elif not ((di == -1 and i == 0) or (dj == -1 and j == 0)):
                        matrix[row, row] += gx[k] * dx * dz[k]
                for nk in (k - 1, k + 1):
                    if 0 <= nk < nz:
                        conductance = dx * dx / (
                            dz[k] / (2 * diffusivity[k])
                            + dz[nk] / (2 * diffusivity[nk]))
                        matrix[row, row] += conductance
                        matrix[row, idx(i, j, nk)] -= conductance
                    elif nk < 0:
                        matrix[row, row] += gz_top * dx * dx
                        if model == "da":
                            rhs[row] += robin_source[i, j] * dx * dx
                    else:
                        matrix[row, row] += gz_bottom * dx * dx

    matrix = matrix.tocsr()
    diagonal = matrix.diagonal()
    iterations = []
    phi, info = cg(
        matrix, rhs, rtol=rtol, atol=0, maxiter=5000,
        M=LinearOperator(matrix.shape, matvec=lambda v: v / diagonal),
        callback=lambda _: iterations.append(1),
    )
    if info:
        raise RuntimeError(f"conjugate gradient did not converge: {info}")
    phi = phi.reshape(nxy, nxy, nz)
    q_top = gz_top * phi[:, :, 0]
    if model == "da":
        reflection = np.sum((q_top - robin_source + j_inc) * dx * dx) / p_inc
    else:
        reflection = np.sum((q_top + top) * dx * dx) / p_inc
    transmission = np.sum(
        (gz_bottom * phi[:, :, -1] + bottom) * dx * dx) / p_inc
    lateral = (np.sum(gx[None, :] * phi[-1, :, :] * dx * dz[None, :])
               + np.sum(gx[None, :] * phi[:, -1, :] * dx * dz[None, :])
               ) / p_inc
    absorption = np.sum(mua[None, None, :] * (phi + directional)
                        * dx * dx * dz[None, None, :]) / p_inc
    result = {"R": float(reflection), "T": float(transmission),
              "A": float(absorption), "L": float(lateral),
              "iterations": len(iterations),
              "fluence": phi + directional, "x": x, "z": z}
    result["closure_error"] = (result["R"] + result["T"] + result["A"]
                               + result["L"] - 1)
    return result
