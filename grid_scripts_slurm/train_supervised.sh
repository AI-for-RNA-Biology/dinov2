#!/bin/bash

#SBATCH --job-name retrain_simclr
#SBATCH -p gpu
#SBATCH --gpus rtx3090:1
#SBATCH --cpus-per-task 8              # Request 8 CPU cores to support 4 DataLoader workers (2 per worker)
#SBATCH --mem 32G                      # Increase memory to 16GB to ensure sufficient memory for the job
#SBATCH -t 05:00:00
#SBATCH -A oh-rl
#SBATCH --output logs/train_supervised.log    # Use the second argument to differentiate log files
#SBATCH --nodelist=hgnj05
# Initialize Conda environment
conda activate digitalhisto
echo "Start to run on $(hostname) at $(date +'%F %T')"
cd ..
PYTHONPATH=$(pwd) python dinov2/train/train_supervised.py "$@"
echo "End at $(date +'%F %T')"