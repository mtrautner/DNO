#!/bin/bash
#SBATCH --job-name=dno-hyperparam
#SBATCH --output=logs/slurm-%A_%a.out
#SBATCH --error=logs/slurm-%A_%a.err
#SBATCH --array=68, 71, 81, 94, 95, 96, 97, 98, 99, 100, 101, 103, 104, 105 #0-107%20  # 108 experiments (0-indexed); run 20 in parallel
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:p100:1
#SBATCH --partition=gpu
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
SCRIPT_DIR='/resnick/groups/astuart/trautner/DNO/experiments/dno-hyperparam-helmholtz'
PROJECT_ROOT='/resnick/groups/astuart/trautner/DNO'

# Change to script directory
cd "$SCRIPT_DIR" || {
    echo "Error: Cannot change to script directory: $SCRIPT_DIR"
    exit 1
}

# Ensure CUDA is visible to Python
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}

# Find all experiment directories and sort them
EXPERIMENTS=($(ls -d dno-exp*/ 2>/dev/null | sort | sed 's|/$||'))

# Check if we have any experiments
if [ ${#EXPERIMENTS[@]} -eq 0 ]; then
    echo "Error: No experiment directories found in $SCRIPT_DIR"
    echo "Current directory: $(pwd)"
    echo "Directory contents:"
    ls -la
    exit 1
fi

# Check if array task ID is valid
if [ $SLURM_ARRAY_TASK_ID -ge ${#EXPERIMENTS[@]} ]; then
    echo "Error: Array task ID $SLURM_ARRAY_TASK_ID exceeds number of experiments (${#EXPERIMENTS[@]})"
    exit 1
fi

# Get the experiment for this array task
EXP_DIR="${EXPERIMENTS[$SLURM_ARRAY_TASK_ID]}"
# Make it an absolute path
EXP_DIR="$SCRIPT_DIR/$EXP_DIR"
EXP_NAME=$(basename "$EXP_DIR")

# Check if experiment directory exists
if [ ! -d "$EXP_DIR" ]; then
    echo "Error: Experiment directory $EXP_DIR not found"
    exit 1
fi

# Check if config file exists
CONFIG_FILE="$EXP_DIR/config.yml"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Config file $CONFIG_FILE not found"
    exit 1
fi

echo "=========================================="
echo "Starting experiment: $EXP_NAME"
echo "Task ID: $SLURM_ARRAY_TASK_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Time: $(date)"
echo "=========================================="

# Change to project root
cd "$PROJECT_ROOT" || {
    echo "Error: Cannot change to project root: $PROJECT_ROOT"
    exit 1
}

# Activate conda environment if needed (uncomment and modify if using conda)
# source activate your_env_name
# Verify PyTorch can see CUDA before training

python -c "import torch; print(f'PyTorch CUDA available: {torch.cuda.is_available()}'); print(f'Device count: {torch.cuda.device_count() if torch.cuda.is_available() else 0}')"

# Run the training script
python -u train_dno.py "$CONFIG_FILE"

EXIT_CODE=$?

echo "=========================================="
echo "Finished experiment: $EXP_NAME"
echo "Exit code: $EXIT_CODE"
echo "Time: $(date)"
echo "=========================================="

exit $EXIT_CODE
