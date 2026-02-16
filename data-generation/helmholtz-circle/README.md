# Helmholtz equation on a circle

Solver for the variant

- **PDE:** \(-\Delta u - \omega^2 a(x,y)\, u = 0\) in \(D\) (unit disk),
- **BC:** \(u = b\) on \(\partial D\) (Dirichlet),

with:
- \(b \sim U[0.25, 5]\),
- \(a = \sum_{i=1}^n A_i \exp\bigl(-\frac{(x_i-x)^2+(y_i-y)^2}{2\sigma_i^2}\bigr)\), then normalized to \(\bar{a} = \frac{a - \min a}{\max a - \min a}\) in \([0,1]\).

## Dependencies

- FEniCSx (dolfinx), PETSc, UFL
- gmsh (for the disk mesh): `pip install gmsh` or `conda install -c conda-forge gmsh`
- mpi4py, numpy

Example conda env (similar to LDC):

```bash
conda create -n helmholtz-circle -c conda-forge fenics-dolfinx gmsh mpi4py numpy
conda activate helmholtz-circle
```

## Usage

```bash
# Default: 10 samples, 128×128 grid, output helmholtz_circle.npz
python solve_helmholtz.py

# More samples and custom output
python solve_helmholtz.py -n 100 -o my_data.npz

# Options
python solve_helmholtz.py -n 50 --omega 1.5 --n-gaussians 10 --grid-size 128 --cell-size 0.03 --seed 42
```

Output `.npz` contains:
- `coeffs`: (N, 128, 128) – normalized coefficient \(\bar{a}\) on the grid (0 outside disk)
- `bcs`: (N,) – Dirichlet value \(b\) for each sample
- `sols`: (N, 128, 128) – solution \(u\) on the grid (0 outside disk)

Grid covers \([-1,1]\times[-1,1]\); points outside the unit disk are set to 0 so the format matches the rectangular Helmholtz pipeline (e.g. `process_data_dno.py` / `process_data_fno.py` can be adapted to this dataset).
