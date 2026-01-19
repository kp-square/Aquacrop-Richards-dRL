This project is written in Python. It contains simulation environments AquaCrop and AquaCrop-Richards
in /aquacrop directory. OpenAI Gymnasium environment are created in aquacropGymEnv/auqacrop_env.py. 

# Objective is to compare between reinforcement learning and genetic algorithm for optimization in AquaCrop.
We need to somehow make use of AquaCrop-Richards

Genetic Algorithm is implemented in GA/ga_de.py and GA/main.py
PPO, a dRL algorithm is implemented in ppo/PPO.py and ppo/main.py

Genetic Algorithm learns 8 parameters as policy.
policy = [w1, ..., w4, r1, ... r4]

w1 to w4 correspond to normalized (0 to 1) threshold of soil water depletion.
r1 to r4 correspond to normalized (0 to 1) threshold of rainfall in mm for next d days.

'd' represents the gap (in days) between the two successive irrigation.
We ideally want to run experiments for d = 3, 5 and 7.

We have two models AquaCrop and AquaCrop-Richards, which produce similar results.
But AquaCrop-Richards is roughly 300 times slower in runtime.

So, the strategies are

- Train a PPO dRL model from scratch using AquaCrop and then fine tune it using AquaCrop-Richards.
- Use GA DE to find the best threshold for AquaCrop.
- Generate the data to learn this policy using Neural Network, which means from this data, we will train a Critic and Actor of PPO to give some initial knowledge, and finally after the models are trained we will fine-tune it using PPO dRL. 
- Finally, use these trained Actor, Critic model to again fine-tune in AquaCrop-Richards.
- Results for both AquaCrop and AquaCrop-Richards will be obtained. 
- The comparison will be between outputs of AquaCrop and AquaCrop-Richards and also between dRL and GA.
- Also, we will observed in dRL after GA improves the results compared to without GA.

There's already code to apply PPO and GA. Now your role is to design experiments, adding necessary code.
Make sure you add very less code, fix if bugs are found. The experiments should be comprehensive.

The experiment will be executed in super computer cluster with slurm.
Write the script files (.sh) to run the experiments. Write multiple script files with proper naming convention.

Example to run GA is 
```
#!/bin/bash
#
#PBS -N Aquacrop_bin
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64gb
#SBATCH --time=72:00:00
#SBATCH --output=gade_bin_Aquacrop.out

cd $SLURM_SUBMIT_DIR
cd /home/kpanthi/dev/thesis/aquacrop-richards/
module load anaconda3/2023.09-0


# Run V2.py with the parameters
/home/kpanthi/.conda/envs/drl/bin/python -m GA.main --seed 83 --use_richards False --action_set 'binary' --parallel True
```


Example to run PPO is 

```commandline
#!/bin/bash
#
#PBS -N Aquacrop_bin
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32gb
#SBATCH --time=72:00:00
#SBATCH --output=ppo_bin_Aquacrop.out

cd $SLURM_SUBMIT_DIR
cd /home/kpanthi/dev/thesis/aquacrop-richards/
module load anaconda3/2023.09-0


# Run V2.py with the parameters
/home/kpanthi/.conda/envs/drl/bin/python -m ppo.main --seed 75 --use_richards False --action_set 'binary' --parallel False

```
