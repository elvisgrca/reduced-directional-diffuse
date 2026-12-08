"""Boundary mismatch factor shared by the DA and RDD solvers."""


def boundary_factor(n=1.4):
    """Return A = (1 + R_eff) / (1 - R_eff) for tissue index n, Eq. (4)."""
    r_eff = -1.440 / n**2 + 0.710 / n + 0.668 + 0.0636 * n
    return (1 + r_eff) / (1 - r_eff)
