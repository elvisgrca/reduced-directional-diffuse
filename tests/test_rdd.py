import numpy as np

from rdd.rdd_1d import solve_rdd_1d
from rdd.rdd_2d import solve_2d, solve_layered_2d
from rdd.rdd_3d import solve_3d, solve_3d_quarter

SKIN = [
    {"thickness": 0.118, "mua": 1.5491, "musp": 4.34},
    {"thickness": 1.610, "mua": 0.0090, "musp": 1.8170},
    {"thickness": 2.000, "mua": 0.1297, "musp": 2.4091},
]


def check(result, tolerance):
    assert abs(result["closure_error"]) < tolerance
    assert np.min(result.get("fluence", 0.0)) >= 0


def test_1d():
    for length in (0.5, 7.0, 400.0):
        check(solve_rdd_1d(0.1, 0.3, length), 2e-5)


def test_2d():
    for model in ("da", "rdd"):
        check(solve_2d(0.1, 0.3, 10, 3, 31, 21, 4, model), 2e-2)
        check(solve_layered_2d(SKIN, 10, 31, 60, 4, model), 2e-2)


def test_3d():
    for model in ("da", "rdd"):
        for n in (1.0, 1.4):
            check(solve_3d(0, 0, 6, 3.728, 9, 9, 15, 1.5, model, n=n,
                           layers=SKIN), 3e-2)


def test_3d_quarter():
    edges = np.linspace(0, 3.728, 31)
    for model in ("da", "rdd"):
        check(solve_3d_quarter(SKIN, edges, 5.0, 8, 2.5, model), 1e-6)


if __name__ == "__main__":
    for test in (test_1d, test_2d, test_3d, test_3d_quarter):
        test()
    print("all checks passed")
