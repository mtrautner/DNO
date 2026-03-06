#!/bin/bash
#SBATCH --job-name=apply-projection-helmholtz
#SBATCH --output=logs/slurm-apply-projection-%j.out
#SBATCH --error=logs/slurm-apply-projection-%j.err
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:p100:1
#SBATCH --partition=gpu
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

# Apply FNO models to test data and evaluate projection error onto first 24
# Dirichlet Laplacian eigenfunctions on the circle. Processes all fno-exp*/
# and fno-project-exp*/ experiments that have model_dict.pt.

# Create logs directory if it doesn't exist
mkdir -p logs

# Activate conda environment (source needed for non-interactive batch jobs)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate python3.12

# Load cuda module
module load cuda/11.8

# Set paths (adjust for your cluster)
SCRIPT_DIR='/resnick/groups/astuart/trautner/DNO/experiments/data-efficiency-helmholtz'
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

echo "=========================================="
echo "Job started at: $(date)"
echo "Working directory: $(pwd)"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "=========================================="

# Change to project root (apply-projection.py needs to import from model/)
cd "$PROJECT_ROOT" || {
    echo "Error: Cannot change to project root: $PROJECT_ROOT"
    exit 1
}

# Verify PyTorch can see CUDA
echo "Checking PyTorch CUDA..."
python -c "import torch; print('PyTorch CUDA available:', torch.cuda.is_available()); print('Device count:', torch.cuda.device_count() if torch.cuda.is_available() else 0)"

# Run apply-projection.py (script discovers fno-exp*/ and fno-project-exp*/ with model_dict.pt)
echo "=========================================="
echo "Running apply-projection.py..."
echo "=========================================="

python -u "$SCRIPT_DIR/apply-projection.py"

EXIT_CODE=$?

echo "=========================================="
echo "Job finished at: $(date)"
echo "Exit code: $EXIT_CODE"
echo "=========================================="

exit $EXIT_CODE
