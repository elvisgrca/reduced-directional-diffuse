"""Cell-centered finite-volume DA and RDD in an x-z domain."""
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from .boundary import boundary_factor

MODELS = ("da", "rdd")


def _check_model(model):
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")


def solve_2d(mua, musp, width, depth, nx, nz, source_width, model, n=1.4,
             lateral_reflective=False):
    """Homogeneous x-z domain illuminated by a top-hat of `source_width`.

    For RDD the directional population is the exact cell average of the
    attenuated beam and enters the diffuse equation as a volume source
    (Eq. 7); DA receives the beam through the nonhomogeneous Robin
    condition, Eq. (3). Returns R, T, absorbed A and lateral escape L.
    """
    _check_model(model)
    dx, dz = width / nx, depth / nz
    x = (np.arange(nx) + 0.5) * dx - width / 2
    j_inc = (np.abs(x) <= source_width / 2).astype(float)
    p_inc = float(j_inc.sum() * dx)
    diffusivity = 1 / (3 * (mua + musp))
    factor = boundary_factor(n)
    gx = 1 / (2 * factor + dx / (2 * diffusivity))
    gz = 1 / (2 * factor + dz / (2 * diffusivity))
    source_factor_z = 2 * factor * gz

    if model == "rdd":
        mutr = mua + musp
        cell_average = (np.exp(-mutr * np.arange(nz) * dz)
                        * (1 - np.exp(-mutr * dz)) / (mutr * dz))
        directional = j_inc[:, None] * cell_average[None, :]
        volume_source = musp * directional
        directional_exit = j_inc * np.exp(-mutr * depth)
    else:
        directional = np.zeros((nx, nz))
        volume_source = directional

    size = nx * nz
    matrix = lil_matrix((size, size))
    rhs = np.zeros(size)

    def idx(i, k):
        return i * nz + k

    for i in range(nx):
        for k in range(nz):
            row = idx(i, k)
            matrix[row, row] = mua * dx * dz
            rhs[row] = volume_source[i, k] * dx * dz
            for di, dk, conductance in (
                (-1, 0, diffusivity * dz / dx), (1, 0, diffusivity * dz / dx),
                (0, -1, diffusivity * dx / dz), (0, 1, diffusivity * dx / dz),
            ):
                ni, nk = i + di, k + dk
                if 0 <= ni < nx and 0 <= nk < nz:
                    matrix[row, row] += conductance
                    matrix[row, idx(ni, nk)] -= conductance
                else:
                    if di and lateral_reflective:
                        continue
                    matrix[row, row] += gx * dz if di else gz * dx
                    if model == "da" and dk == -1 and j_inc[i]:
                        rhs[row] += source_factor_z * (
                            2 / (1 + (factor - 1) / (factor + 1))) * dx

    phi = spsolve(matrix.tocsr(), rhs).reshape(nx, nz)
    q_top = gz * phi[:, 0]
    q_bottom = gz * phi[:, -1]
    if model == "da":
        r_eff = (factor - 1) / (factor + 1)
        q_top -= source_factor_z * 2 * j_inc / (1 + r_eff)
        reflection = np.sum((q_top + j_inc) * dx) / p_inc
        transmission = np.sum(q_bottom * dx) / p_inc
    else:
        reflection = np.sum(q_top * dx) / p_inc
        transmission = np.sum((q_bottom + directional_exit) * dx) / p_inc
    absorption = mua * (phi + directional).sum() * dx * dz / p_inc
    lateral = 0.0 if lateral_reflective else (
        np.sum(gx * phi[0, :] * dz) + np.sum(gx * phi[-1, :] * dz)) / p_inc
    return _result(reflection, transmission, absorption, lateral,
                   phi + directional)


def solve_layered_2d(layers, width, nx, nz, source_width, model, n=1.4):
    """Layered x-z domain; `layers` is a list of dicts with keys
    `thickness` (mm), `mua` and `musp` (1/mm), from the surface down.

    Adjacent cells exchange diffuse power through the series conductance of
    Eq. (16), which keeps the normal current continuous at interfaces.
    """
    _check_model(model)
    depth = sum(layer["thickness"] for layer in layers)
    dx, dz = width / nx, depth / nz
    x = (np.arange(nx) + 0.5) * dx - width / 2
    z = (np.arange(nz) + 0.5) * dz
    j_inc = (np.abs(x) <= source_width / 2).astype(float)
    p_inc = j_inc.sum() * dx
    mua, musp = _layer_properties(layers, z)
    diffusivity = 1 / (3 * (mua + musp))
    factor = boundary_factor(n)

    directional = np.zeros((nx, nz))
    directional_exit = j_inc.copy()
    if model == "rdd":
        for k in range(nz):
            mutr = mua[k] + musp[k]
            directional[:, k] = (directional_exit
                                 * (1 - np.exp(-mutr * dz)) / (mutr * dz))
            directional_exit = directional_exit * np.exp(-mutr * dz)
    else:
        directional_exit[:] = 0
    volume_source = musp[None, :] * directional

    size = nx * nz
    matrix = lil_matrix((size, size))
    rhs = np.zeros(size)

    def idx(i, k):
        return i * nz + k

    top_g = 1 / (2 * factor + dz / (2 * diffusivity[0]))
    bottom_g = 1 / (2 * factor + dz / (2 * diffusivity[-1]))
    side_g = 1 / (2 * factor + dx / (2 * diffusivity))
    robin_source = (2 * factor * top_g) * 2 * j_inc / (
        1 + (factor - 1) / (factor + 1))

    for i in range(nx):
        for k in range(nz):
            row = idx(i, k)
            matrix[row, row] = mua[k] * dx * dz
            rhs[row] = volume_source[i, k] * dx * dz
            for di in (-1, 1):
                if 0 <= i + di < nx:
                    conductance = diffusivity[k] * dz / dx
                    matrix[row, row] += conductance
                    matrix[row, idx(i + di, k)] -= conductance
                else:
                    matrix[row, row] += side_g[k] * dz
            for dk in (-1, 1):
                nk = k + dk
                if 0 <= nk < nz:
                    resistance = (dz / (2 * diffusivity[k])
                                  + dz / (2 * diffusivity[nk]))
                    matrix[row, row] += dx / resistance
                    matrix[row, idx(i, nk)] -= dx / resistance
                elif dk == -1:
                    matrix[row, row] += top_g * dx
                    if model == "da":
                        rhs[row] += robin_source[i] * dx
                else:
                    matrix[row, row] += bottom_g * dx

    phi = spsolve(matrix.tocsr(), rhs).reshape(nx, nz)
    q_top = top_g * phi[:, 0]
    q_bottom = bottom_g * phi[:, -1]
    if model == "da":
        reflection = np.sum((q_top - robin_source + j_inc) * dx) / p_inc
    else:
        reflection = np.sum(q_top * dx) / p_inc
    transmission = np.sum((q_bottom + directional_exit) * dx) / p_inc
    absorption = np.sum(mua[None, :] * (phi + directional)) * dx * dz / p_inc
    lateral = np.sum(side_g * (phi[0, :] + phi[-1, :])) * dz / p_inc
    return _result(reflection, transmission, absorption, lateral,
                   phi + directional)


def _layer_properties(layers, z):
    mua, musp = np.empty(z.size), np.empty(z.size)
    edge = 0.0
    for layer in layers:
        inside = (z >= edge) & (z < edge + layer["thickness"])
        mua[inside], musp[inside] = layer["mua"], layer["musp"]
        edge += layer["thickness"]
    return mua, musp


def _result(reflection, transmission, absorption, lateral, fluence):
    result = {"R": float(reflection), "T": float(transmission),
              "A": float(absorption), "L": float(lateral),
              "fluence": fluence}
    result["closure_error"] = (result["R"] + result["T"] + result["A"]
                               + result["L"] - 1)
    return result
