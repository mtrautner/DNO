#!/bin/bash
# Script to create conda environment for lid-driven cavity flow solver

echo "Creating conda environment 'ldc_fenicsx'..."

# Initialize conda for bash shell
eval "$(conda shell.bash hook)"

# Create environment with FEniCSx first (this will install compatible Python version)
conda create -n ldc_fenicsx -c conda-forge fenics-dolfinx -y

# Activate environment
conda activate ldc_fenicsx

# Verify activation
echo "Active environment: $CONDA_DEFAULT_ENV"
echo "Python location: $(which python)"

# Install additional packages
echo "Installing additional packages..."
conda install -c conda-forge numpy scipy matplotlib tqdm jupyter ipykernel -y

# Verify FEniCSx installation
echo ""
echo "Verifying FEniCSx installation..."
python -c "from dolfinx import mesh; print('✓ FEniCSx (dolfinx) is installed correctly')" || echo "✗ FEniCSx installation failed"

echo ""
echo "Environment 'ldc_fenicsx' created successfully!"
echo ""
echo "To activate it in a new terminal, run:"
echo "  conda activate ldc_fenicsx"
echo ""
echo "To verify it's working, run:"
echo "  python -c 'from dolfinx import mesh; print(\"FEniCSx is working!\")'"
