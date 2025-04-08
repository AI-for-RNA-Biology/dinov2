#!/bin/bash

#SBATCH --job-name retrain_dinov2
#SBATCH -p gpu
#SBATCH --gpus rtx3090:1
#SBATCH --cpus-per-task 8              # Request 8 CPU cores to support 4 DataLoader workers (2 per worker)
#SBATCH --mem 256G                      # Increase memory to 32GB to ensure sufficient memory for the job
#SBATCH -t 23:00:00
#SBATCH -A oh-rl
#SBATCH --output logs/train.log    # Use the second argument to differentiate log files

# Initialize Conda environment
conda activate digitalhisto
echo "Start to run on $(hostname) at $(date +'%F %T')"
cd ..

# Run the training script with default arguments
PYTHONPATH=$(pwd) python dinov2/train/train.py $1 

echo "End at $(date +'%F %T')"