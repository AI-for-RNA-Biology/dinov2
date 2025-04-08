#!/bin/bash

#SBATCH --job-name retrain_simclr
#SBATCH -p gpu
#SBATCH --gpus h100:1
#SBATCH --cpus-per-task 8              # Request 8 CPU cores to support 4 DataLoader workers (2 per worker)
#SBATCH --mem 32G                      # Increase memory to 16GB to ensure sufficient memory for the job
#SBATCH -t 01:00:00
#SBATCH -A oh-rl
#SBATCH --output logs/trainh100_$2.log    # Use job ID to differentiate log files

# Initialize Conda environment
eval "$(/idiap/temp/${USER}/mambaforge/bin/conda shell.bash hook)"
conda activate digitalhisto

echo "Start to run on $(hostname) at $(date +'%F %T')"
cd ..
# Run the training script with default arguments
PYTHONPATH=$(pwd) python dinov2/train/train.py $1 $2

echo "End at $(date +'%F %T')"