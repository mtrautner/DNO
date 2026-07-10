#!/bin/bash
#SBATCH --job-name=regression-helmholtz
#SBATCH --output=logs/slurm-%A_%a.out
#SBATCH --error=logs/slurm-%A_%a.err
#SBATCH --array=0-109%20  # 110 experiments (0-indexed); run 20 in parallel
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:p100:1
#SBATCH --partition=gpu
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

# Create logs directory if it doesn't exist
mkdir -p logs

# Activate conda environment
conda init
conda activate python3.12

# Load cuda module
module load cuda/11.8

# Set script directory (adjust path as needed for your cluster)
SCRIPT_DIR='/resnick/groups/astuart/trautner/DNO/experiments/regression-helmholtz'
PROJECT_ROOT='/resnick/groups/astuart/trautner/DNO'

# Fall back to paths relative to this script when run outside the cluster
if [ ! -d "$SCRIPT_DIR" ]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
fi

cd "$SCRIPT_DIR" || { echo "Error: cannot cd to $SCRIPT_DIR"; exit 1; }

# Find all experiment directories and sort them
EXPERIMENTS=($(ls -d reg-exp*/ 2>/dev/null | sort | sed 's|/$||'))
if [ ${#EXPERIMENTS[@]} -eq 0 ]; then
    echo "Error: No reg-exp* directories found in $SCRIPT_DIR. Run gen-configs.py first."
    exit 1
fi

run_one() {
    local exp_name="$1"
    local config_file="$SCRIPT_DIR/$exp_name/config.yml"
    if [ ! -f "$config_file" ]; then
        echo "Error: config file $config_file not found"; return 1
    fi
    echo "=========================================="
    echo "Starting experiment: $exp_name"
    echo "Time: $(date)"
    echo "=========================================="
    ( cd "$PROJECT_ROOT" && python -u train_regression.py "$config_file" )
    local code=$?
    echo "Finished $exp_name (exit $code) at $(date)"
    return $code
}

if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
    # SLURM array mode: run the single experiment for this task id
    if [ "$SLURM_ARRAY_TASK_ID" -ge ${#EXPERIMENTS[@]} ]; then
        echo "Error: array task ID $SLURM_ARRAY_TASK_ID exceeds number of experiments (${#EXPERIMENTS[@]})"
        exit 1
    fi
    run_one "${EXPERIMENTS[$SLURM_ARRAY_TASK_ID]}"
    exit $?
else
    # Direct mode: run every experiment sequentially
    echo "Running all ${#EXPERIMENTS[@]} experiments sequentially..."
    for exp_name in "${EXPERIMENTS[@]}"; do
        run_one "$exp_name"
    done
    echo "All experiments complete."
fi
