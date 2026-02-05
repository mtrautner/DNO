# Lid-Driven Cavity Flow Data Generation

This directory contains code to generate data for the lid-driven cavity flow problem, a classic benchmark in computational fluid dynamics.

## Problem Description

The lid-driven cavity flow is a square domain [0,1] × [0,1] with:
- **Top wall (y=1)**: Moving with velocity U=1 in the x-direction
- **Other walls**: Stationary (no-slip boundary conditions)
- **Flow**: Incompressible, viscous Navier-Stokes equations

The problem is characterized by the Reynolds number:
\[
Re = \frac{UL}{\nu}
\]
where U=1 is the lid velocity, L=1 is the domain size, and ν is the kinematic viscosity.

## Files

- `solve_ldc.py`: Main solver script that generates lid-driven cavity flow data
- `data_vis.ipynb`: Jupyter notebook for visualizing the generated data
- `README.md`: This file

## Usage

### Basic Usage

Generate data with default parameters (10 samples, Re=[100, 400, 1000, 3200], 128×128 grid):

```bash
python solve_ldc.py
```

### Command Line Options

```bash
python solve_ldc.py [OPTIONS]
```

Options:
- `--n_samples N`: Number of simulations (default: 10)
- `--nx N`: Grid resolution in x-direction (default: 128)
- `--ny N`: Grid resolution in y-direction (default: 128)
- `--Re R1 R2 ...`: Reynolds numbers to use (default: [100, 400, 1000, 3200])
- `--dt DT`: Time step size (default: 0.001)
- `--T T`: Total simulation time (default: 5.0)
- `--save_every N`: Save solution every N time steps (default: 10)
- `--output FILE`: Output NumPy filename (default: ldc_flow_2d.npz)
- `--no_random_init`: Start from rest instead of random initial conditions
- `--seed SEED`: Random seed for reproducibility

### Examples

Generate 20 samples with custom Reynolds numbers:
```bash
python solve_ldc.py --n_samples 20 --Re 100 500 1000 2000 5000
```

Generate high-resolution data (256×256 grid):
```bash
python solve_ldc.py --nx 256 --ny 256 --output ldc_flow_2d_256.npz
```

Generate data starting from rest (no random initial conditions):
```bash
python solve_ldc.py --no_random_init --n_samples 5
```

Generate data with custom stabilization and polynomial degree:
```bash
python solve_ldc.py --stabilization SUPG --degree 3 --Re 5000 10000
```

## Output Format

The solver generates a NumPy compressed file (.npz) with the following structure:

```
velocity: (n_samples, n_time, ny, nx, 2)
    Velocity field [u, v] at each time step
pressure: (n_samples, n_time, ny, nx)
    Pressure field at each time step
t: (n_samples, n_time)
    Time points for each simulation
Re: (n_samples,)
    Reynolds number for each simulation
```

Metadata (stored as arrays):
- `nx`, `ny`: Grid resolution
- `dt`: Time step size
- `T`: Total simulation time
- `save_every`: Save frequency
- `n_samples`: Number of simulations
- `degree`: Polynomial degree used

## Numerical Method

The solver uses:
- **Finite element method (FEniCS)** with C++ backend for high performance
- **Taylor-Hood elements**: P2 (quadratic) for velocity, P1 (linear) for pressure
- **Backward Euler (implicit)** time stepping for stability at high Reynolds numbers
- **Stabilization methods** for high Reynolds numbers:
  - **SUPG** (Streamline Upwind Petrov-Galerkin): Recommended for convection-dominated flows
  - **PSPG** (Pressure Stabilizing Petrov-Galerkin): Alternative stabilization
  - **None**: No stabilization (may be unstable at high Re)
- **MUMPS solver**: Parallel direct solver for linear systems

## Visualization

Use the `data_vis.ipynb` notebook to visualize the generated data:
- Velocity fields with streamlines
- Vorticity contours
- Pressure fields
- Comparison across different Reynolds numbers

## Notes

- The solver is designed for **high Reynolds numbers** (Re up to 10,000+)
- Uses **SUPG stabilization** by default for convection-dominated flows
- For very high Re (> 10,000), consider:
  - Using smaller time steps (`--dt 0.0005` or smaller)
  - Increasing polynomial degree (`--degree 3`)
  - Using finer mesh (`--nx 256 --ny 256`)
- Random initial conditions help explore different flow patterns
- The FEniCS C++ backend provides significant performance improvements over pure Python implementations
- For parallel execution, set `OMP_NUM_THREADS` environment variable

## Dependencies

- **FEniCSx** (required): C++ backend for high-performance finite element computations
- numpy (for data storage and manipulation)
- scipy (for Gaussian filtering of initial conditions)
- matplotlib (for visualization in notebook)
- tqdm (for progress bars)
- jupyter (for visualization notebook)
- mpi4py (for parallel execution)

### Setting Up the Environment

The easiest way to set up all dependencies is to use the provided conda environment file:

**Option 1: Using the environment.yml file (recommended)**
```bash
cd data-generation/LDC
conda env create -f environment.yml
conda activate ldc_fenicsx
```

**Option 2: Using the setup script**
```bash
cd data-generation/LDC
chmod +x create_env.sh
./create_env.sh
conda activate ldc_fenicsx
```

**Option 3: Manual installation (if the above methods have dependency conflicts)**
```bash
# Create environment with FEniCSx first (this will install compatible Python version)
conda create -n ldc_fenicsx -c conda-forge fenics-dolfinx -y
conda activate ldc_fenicsx

# Install additional packages
conda install -c conda-forge numpy scipy matplotlib tqdm jupyter ipykernel -y
```

If you encounter dependency conflicts, try Option 3, which installs FEniCSx first and lets conda resolve compatible versions of other packages automatically.

### Troubleshooting

**Problem: "FEniCSx not available" error even after installation**

This usually means the conda environment isn't activated properly. Check:

1. **Verify the environment is activated:**
   ```bash
   conda activate ldc_fenicsx
   which python
   ```
   The Python path should contain `ldc_fenicsx`, not `anaconda3` or `base`.

2. **Check if FEniCSx is installed:**
   ```bash
   conda activate ldc_fenicsx
   python -c "from dolfinx import mesh; print('FEniCSx is working!')"
   ```

3. **Use the check script:**
   ```bash
   cd data-generation/LDC
   ./check_env.sh
   ```

4. **If FEniCSx is missing, reinstall it:**
   ```bash
   conda activate ldc_fenicsx
   conda install -c conda-forge fenics-dolfinx -y
   ```

**Problem: Environment activation doesn't work in your terminal**

If `conda activate` doesn't work, you may need to initialize conda:
```bash
# For bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ldc_fenicsx

# For zsh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ldc_fenicsx
```

For more information about FEniCSx, see: https://fenicsproject.org/
