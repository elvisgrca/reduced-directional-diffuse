"""RDD in a homogeneous one-dimensional slab."""
import numpy as np
from scipy.integrate import solve_bvp, trapezoid

from .boundary import boundary_factor


def solve_rdd_1d(mua, musp, length, points=401, j_inc=1.0, n=1.4,
                 sample_z=None):
    """Solve RDD in a slab of thickness `length` (mm).

    The directional population has forward and backward components with
    repeated Fresnel reflection at both faces, Eq. (11). It feeds the diffuse
    field through mus' (Eq. 7), which satisfies the homogeneous Robin
    condition, Eq. (12). Returns reflectance R, transmittance T and absorbed
    fraction A.
    """
    if min(mua, musp) < 0 or length <= 0 or points < 5:
        raise ValueError("invalid model parameters")
    mutr = mua + musp
    diffusivity = 1.0 / (3.0 * mutr)
    factor = boundary_factor(n)
    z = np.linspace(0.0, length, points)

    r0 = ((n - 1) / (n + 1)) ** 2
    b_plus_0 = j_inc / (1 - r0**2 * np.exp(-2 * mutr * length))

    def directional(position):
        return (
            b_plus_0 * np.exp(-mutr * position)
            + r0 * b_plus_0 * np.exp(-2 * mutr * length + mutr * position)
        )

    def ode(position, state):
        phi, derivative = state
        return np.vstack((
            derivative,
            (mua * phi - musp * directional(position)) / diffusivity,
        ))

    def bc(left, right):
        return np.array([
            left[0] / (2 * factor) - diffusivity * left[1],
            right[0] / (2 * factor) + diffusivity * right[1],
        ])

    solution = solve_bvp(ode, bc, z, np.zeros((2, z.size)), tol=1e-9,
                         max_nodes=20000)
    if not solution.success:
        raise RuntimeError(solution.message)
    phi, derivative = solution.sol(z)
    directional_reflection = (1 - r0) * r0 * b_plus_0 * np.exp(
        -2 * mutr * length)
    directional_transmission = (1 - r0) * b_plus_0 * np.exp(-mutr * length)
    reflection = (diffusivity * derivative[0]
                  + directional_reflection) / j_inc
    transmission = (directional_transmission
                    - diffusivity * derivative[-1]) / j_inc
    integration_z = np.linspace(
        0.0, length, max(points, int(np.ceil(mutr * length / 0.01)) + 1))
    absorption = trapezoid(
        mua * (directional(integration_z)
               + solution.sol(integration_z)[0]),
        integration_z,
    ) / j_inc
    result = {
        "R": float(reflection),
        "T": float(transmission),
        "A": float(absorption),
        "closure_error": float(reflection + transmission + absorption - 1),
    }
    if sample_z is not None:
        sample_z = np.asarray(sample_z)
        result["fluence"] = solution.sol(sample_z)[0] + directional(sample_z)
    return result
