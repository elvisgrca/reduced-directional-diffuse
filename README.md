# Reduced-Directional Diffuse (RDD) transport

Python implementation of the Reduced-Directional Diffuse (RDD) model for light
transport in biological tissue. RDD adds to the diffusion approximation (DA)
one analytically propagated directional population, coupled conservatively to
the diffuse field. It uses only the absorption coefficient `mua` and the
reduced scattering coefficient `musp`.

## Contents

| Module | Geometry | Solver |
|---|---|---|
| `rdd/rdd_1d.py` | homogeneous slab | boundary-value problem (`scipy.integrate.solve_bvp`) |
| `rdd/rdd_2d.py` | homogeneous and layered x-z domains | finite volumes, direct sparse solver |
| `rdd/rdd_3d.py` | homogeneous and layered 3D domains; quarter domain with a nonuniform depth grid | finite volumes, direct sparse solver or preconditioned conjugate gradient |
| `rdd/boundary.py` | boundary mismatch factor | |

The 2D and 3D solvers also provide DA (`model="da"`), which solves the same
sparse system without the directional population.

Units are millimetres and inverse millimetres. Each solver returns the
reflected (`R`), transmitted (`T`), absorbed (`A`) and, in 2D and 3D,
laterally escaped (`L`) fractions of the incident power, together with the
fluence on the grid.

## Use

```bash
python -m pip install -r requirements.txt
python examples/skin_quarter_domain.py
python tests/test_rdd.py
```

Run these from the repository root (on Windows PowerShell, set
`$env:PYTHONPATH="."` first if `rdd` is not found).

```python
from rdd.rdd_3d import solve_3d

layers = [
    {"thickness": 0.118, "mua": 1.5491, "musp": 4.34},
    {"thickness": 1.610, "mua": 0.0090, "musp": 1.8170},
    {"thickness": 2.000, "mua": 0.1297, "musp": 2.4091},
]
result = solve_3d(0, 0, width=6, depth=3.728, nx=31, ny=31, nz=31,
                  source_radius=1.5, model="rdd", n=1.4, layers=layers)
print(result["R"], result["T"], result["A"], result["L"])
```

## Citation

E. A. García-Cortés, J. C. Pérez-Sansalvador, L. M. Oliveira, I. Meglinski,
and T. Spezzia-Mazzocco, "Conservative directional correction to diffuse
radiative transfer in biological tissues," submitted to Applied Optics (2026).

## License

MIT License.
