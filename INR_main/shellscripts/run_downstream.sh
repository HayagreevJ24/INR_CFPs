#!/bin/bash
#SBATCH --job-name=INR_downstream_ablation_tests
#SBATCH --account=wilms99
#SBATCH --partition=spgpu
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8g
#SBATCH --time=03:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/home/%u/INR_CFPs/INR_main/shellscripts/%x-%A_node%a.log
#SBATCH --error=/home/%u/INR_CFPs/INR_main/shellscripts/%x-%A_node%a.err

set -e
cd ~/INR_CFPs
module load python/3.13.2
module load cuda/12.8.1
module load cudnn/12.8-v9.10.0
source ./INR_main/venv/bin/activate


echo "=========================================="
echo "JOB and STDOUT LOGS: INR TRAIN"
echo "Job Name: $SLURM_JOB_NAME"
echo "Job ID: $SLURM_JOB_ID"
echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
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
echo -e "\nStarting INR training..."


set +e
./INR_main/venv/bin/python ./INR_main/pyscripts/train_encoder+classifier.py -j "$SLURM_JOB_ID"
EXIT_CODE=$?
set -e  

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