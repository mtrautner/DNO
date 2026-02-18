#!/bin/bash
#SBATCH --job-name=cpu-convert
#SBATCH --output=cpu-convert-%j.out
#SBATCH --error=cpu-convert-%j.err
#SBATCH --time=00:05:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:p100:1
#SBATCH --partition=gpu

cd "$(dirname "$0")"
python model-to-cpu.py
