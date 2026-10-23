#!/bin/bash
#SBATCH --job-name=INR_imagenette_retinal_prior
#SBATCH --account=wilms0
#SBATCH --partition=spgpu
#SBATCH --gpus-per-node=1 
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6g
#SBATCH --array=0-11
#SBATCH --time=03-00:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/home/%u/INR_CFPs/INR_main/shellscripts/%x-%A_node%a.log
#SBATCH --error=/home/%u/INR_CFPs/INR_main/shellscripts/%x-%A_node%a.err

set -e
cd ~/INR_CFPs
module load python/3.13.2
module load cuda/12.8.1
module load cudnn/12.8-v9.10.0
source ./INR_main/venv/bin/activate

nodeNumber=$SLURM_ARRAY_TASK_ID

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


# Calculate the start and end indices
if [ $nodeNumber -eq 0 ]; then
    startIndex=0
    endIndex=599
elif [ $nodeNumber -eq 1 ]; then 
    startIndex=600
    endIndex=1199
elif [ $nodeNumber -eq 2 ]; then
    startIndex=1200
    endIndex=1799
elif [ $nodeNumber -eq 3 ]; then
    startIndex=1800
    endIndex=2399
elif [ $nodeNumber -eq 4 ]; then
    startIndex=2400
    endIndex=2999
elif [ $nodeNumber -eq 5 ]; then
    startIndex=3000
    endIndex=3599
elif [ $nodeNumber -eq 6 ]; then
    startIndex=3600
    endIndex=4199
elif [ $nodeNumber -eq 7 ]; then
    startIndex=4200
    endIndex=4799
elif [ $nodeNumber -eq 8 ]; then
    startIndex=4800
    endIndex=5399
elif [ $nodeNumber -eq 9 ]; then
    startIndex=5400
    endIndex=5999
elif [ $nodeNumber -eq 10 ]; then
    startIndex=6000
    endIndex=6599
elif [ $nodeNumber -eq 11 ]; then
    startIndex=6600
    endIndex=7199
fi

set +e
./INR_main/venv/bin/python ./INR_main/pyscripts/INR.py --start_idx $startIndex --end_idx $endIndex --node_number $nodeNumber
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