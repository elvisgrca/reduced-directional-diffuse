"""Production-resolution skin case of the article (phototypes V-VI).

20 x 20 x 15 mm domain, 5 mm radius top-hat, n = 1.4, solved on one quarter
with 40 x 40 x 74 cells.
"""
import numpy as np

from rdd.rdd_3d import solve_3d_quarter

LAYERS = [
    {"thickness": 0.118, "mua": 1.5491, "musp": 4.34},
    {"thickness": 1.610, "mua": 0.0090, "musp": 1.8170},
    {"thickness": 13.272, "mua": 0.1297, "musp": 2.4091},
]


def depth_edges():
    sections = ((0.0, 0.118, 0.025), (0.118, 1.728, 0.1),
                (1.728, 3.728, 0.25), (3.728, 15.0, 0.25))
    edges = [np.linspace(a, b, max(2, int(round((b - a) / step)) + 1))
             for a, b, step in sections]
    return np.unique(np.round(np.concatenate(edges), 8))


if __name__ == "__main__":
    for model in ("da", "rdd"):
        result = solve_3d_quarter(LAYERS, depth_edges(), half_width=10.0,
                                  nxy=40, source_radius=5.0, model=model)
        print(f"{model.upper():3s} R={result['R']:.4f} T={result['T']:.2e} "
              f"A={result['A']:.4f} L={result['L']:.4f} "
              f"closure error={result['closure_error']:.1e}")
