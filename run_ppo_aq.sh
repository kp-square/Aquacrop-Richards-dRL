#!/bin/bash
#
#PBS -N Aquacrop_richards_hourly
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=96gb
#SBATCH --time=72:00:00
#SBATCH --output=Aquacrop_ppo_more.out

cd $SLURM_SUBMIT_DIR
cd /home/kpanthi/dev/thesis/aquacrop-richards/
module load anaconda3/2023.09-0


# Run V2.py with the parameters
/home/kpanthi/.conda/envs/drl/bin/python -m ppo.main --seed 60 --use_richards False --parallel True