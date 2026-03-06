#!/bin/bash
#SBATCH --job-name=apply-projection
#SBATCH --output=logs/slurm-apply-projection-%j.out
#SBATCH --error=logs/slurm-apply-projection-%j.err
#SBATCH --time=1:30:00
#SBATCH --partition=expansion
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

# Create logs directory if it doesn't exist
mkdir -p logs

# Activate conda environment
conda init
conda activate python3.12

# Load cuda module
module load cuda/11.8

# Set script directory (adjust path as needed for your cluster)
SCRIPT_DIR='/resnick/groups/astuart/trautner/DNO/experiments/data-efficiency'
PROJECT_ROOT='/resnick/groups/astuart/trautner/DNO'

# Change to script directory
cd "$SCRIPT_DIR" || {
    echo "Error: Cannot change to script directory: $SCRIPT_DIR"
    exit 1
}

# Ensure CUDA is visible to Python
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}

# Enable Python unbuffered output for real-time logging
export PYTHONUNBUFFERED=1

# Debug: Print environment info
echo "=========================================="
echo "Job started at: $(date)"
echo "Working directory: $(pwd)"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "=========================================="


# Check PyTorch CUDA
echo "Checking PyTorch CUDA..."
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA device count: {torch.cuda.device_count() if torch.cuda.is_available() else 0}')"

# Run the projection script
echo "=========================================="
echo "Running apply-projection.py..."
echo "=========================================="

python -u apply-projection.py

EXIT_CODE=$?

echo "=========================================="
echo "Job finished at: $(date)"
echo "Exit code: $EXIT_CODE"
echo "=========================================="

exit $EXIT_CODE
