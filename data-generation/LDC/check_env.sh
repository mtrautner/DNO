#!/bin/bash
# Script to check if conda environment is properly activated

echo "Checking conda environment status..."
echo ""

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "✗ conda is not available. Please install Anaconda or Miniconda."
    exit 1
fi

# Initialize conda
eval "$(conda shell.bash hook)"

# Check current environment
if [ -z "$CONDA_DEFAULT_ENV" ]; then
    echo "✗ No conda environment is currently active."
    echo ""
    echo "To activate the ldc_fenicsx environment, run:"
    echo "  conda activate ldc_fenicsx"
    exit 1
else
    echo "✓ Active conda environment: $CONDA_DEFAULT_ENV"
fi

# Check Python location
PYTHON_PATH=$(which python)
echo "✓ Python location: $PYTHON_PATH"

# Check if it's in the right environment
if [[ "$PYTHON_PATH" != *"$CONDA_DEFAULT_ENV"* ]]; then
    echo "⚠ Warning: Python path doesn't match active environment!"
    echo "  This might indicate the environment isn't properly activated."
fi

echo ""
echo "Checking for required packages..."

# Check FEniCSx
python -c "from dolfinx import mesh, fem, io; print('✓ FEniCSx (dolfinx) is installed')" 2>/dev/null || echo "✗ FEniCSx (dolfinx) is NOT installed"

# Check other packages
python -c "import numpy; print('✓ numpy is installed')" 2>/dev/null || echo "✗ numpy is NOT installed"
python -c "import scipy; print('✓ scipy is installed')" 2>/dev/null || echo "✗ scipy is NOT installed"
python -c "import matplotlib; print('✓ matplotlib is installed')" 2>/dev/null || echo "✗ matplotlib is NOT installed"
python -c "import tqdm; print('✓ tqdm is installed')" 2>/dev/null || echo "✗ tqdm is NOT installed"

echo ""
echo "Done!"
