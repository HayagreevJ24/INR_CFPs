#!/bin/bash
#SBATCH --job-name=lossVariationwithSeedChange
#SBATCH --account=wilms0
#SBATCH --partition=spgpu
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --mail-user=hayagjey@umich.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=%x-%j.log
#SBATCH --error=%x-%j.err

# Avoid cascading failures: immediate exit
set -e

cd ~/INR_low_res
module load python/3.13.2
module load cuda/12.8.1
module load cudnn/12.8-v9.10.0
source venv/bin/activate
nvidia-smi
python --version
which python


echo "=========================================="
echo "JOB and STDOUT LOGS: Debugging loss with seed change"
echo "Job Name: $SLURM_JOB_NAME"
echo "Job ID: $SLURM_JOB_ID"
echo "Submitted by: $SLURM_JOB_USER"
echo "Partition: $SLURM_JOB_PARTITION"
echo "Node(s) allocated: $SLURM_NODELIST"
echo "Number of nodes: $SLURM_JOB_NUM_NODES"
echo "GPUs per node: $SLURM_GPUS_ON_NODE"
echo "CPUs per task: $SLURM_CPUS_ON_NODE"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"
echo "=========================================="

START_TIME=$(date +%s)
echo -e "\nStarting debugging operation"


set +e
python "DEBUGGING/loss_variation_with_seed_change.py"
EXIT_CODE=$?
set -e  # re-enable exit on error

# Log exit status
echo -e "\n"
if [ $EXIT_CODE -eq 0 ]; then
    echo "Job completed successfully!"
else
    echo "Job failed. Check log file for details."
fi

# Calculate elapsed time
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo "=========================================="
echo "End time: $(date)"
printf "Elapsed time: %02dh %02dm %02ds\n" $((ELAPSED/3600)) $(((ELAPSED%3600)/60)) $((ELAPSED%60))
echo "=========================================="