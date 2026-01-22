#!/bin/bash
# Helper script to automatically set the SLURM array range based on number of experiments
# Usage: ./setup-slurm.sh [max_parallel_jobs]

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Find all experiment directories
EXPERIMENTS=($(ls -d ${SCRIPT_DIR}/fno-exp*/ 2>/dev/null | sort | sed 's|/$||'))
NUM_EXPERIMENTS=${#EXPERIMENTS[@]}

if [ $NUM_EXPERIMENTS -eq 0 ]; then
    echo "Error: No experiment directories found. Run gen-configs.py first."
    exit 1
fi

# Get max parallel jobs (default: 20)
MAX_PARALLEL=${1:-20}

# Calculate array range (0 to NUM_EXPERIMENTS-1)
ARRAY_MAX=$((NUM_EXPERIMENTS - 1))

echo "Found $NUM_EXPERIMENTS experiments"
echo "Setting SLURM array to 0-$ARRAY_MAX with max $MAX_PARALLEL parallel jobs"
echo ""

# Create a temporary script with the correct array range
TMP_SCRIPT="${SCRIPT_DIR}/run-fno-hyper-tmp.sh"
sed "s/#SBATCH --array=.*/#SBATCH --array=0-${ARRAY_MAX}%${MAX_PARALLEL}/" \
    "${SCRIPT_DIR}/run-fno-hyper.sh" > "$TMP_SCRIPT"

# Replace the original script
mv "$TMP_SCRIPT" "${SCRIPT_DIR}/run-fno-hyper.sh"

echo "Updated run-fno-hyper.sh with correct array range"
echo "You can now submit with: sbatch run-fno-hyper.sh"
