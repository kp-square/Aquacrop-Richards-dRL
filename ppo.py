import os
import sys

sys.path.insert(0, os.path.abspath("."))

# from aquacrop.aquacrop.classes import *
from aquacrop.aquacrop.core import *

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from aquacropGymEnv.utils import calc_eto_faopm
from aquacropGymEnv.aquacrop_env import AquaCropEnv, south_carolina_cotton_config
from aquacropGymEnv.utils import evaluate_agent
# from aquacropEnv.utils import calc_eto_faopm

import copy

# import ray

# CP  Lat.(deg)= 40.40  Long.(deg)=101.73  Elev.(m)=1072.
gendf = calc_eto_faopm('data/CPWG_1000.dat', 1995, 40.4, 1072, True,
                       ["simyear", "jday", "minTemp", "maxTemp", "precip", "rad"])
gendf.head()

IRR_CAP = 10_000  # max amount of irrigation (mm/ha) that can be applied in a single season
ACTION_SET = 'binary'  # action sets, alternatives are: 'depth', 'binary', 'smt4'
DAYS_TO_IRR = 1  # 'number of days between irrigation decisons (e.g., 1, 3, 5, 7)

envconfig = south_carolina_cotton_config.copy()  # get default config dictionary
envconfig['gendf'] = gendf  # set weather data
envconfig['year2'] = 70  # end of the train/test split
envconfig['normalize_obs'] = True  # normalize input observation (with a pre calculated mean and standard deviation)
envconfig['include_rain'] = True  # include rainfall within weather data
envconfig['observation_set'] = 'default'  # set of variables to pass to agent
envconfig['max_irr'] = 25  # max irrigation that can be applied in a single irrigation event

envconfig['action_set'] = ACTION_SET  # action sets, alternatives are: 'depth', 'binary', 'smt4'
envconfig['days_to_irr'] = DAYS_TO_IRR  # 'number of days between irrigation decisons (e.g., 1, 3, 5, 7)
envconfig['max_irr_season'] = IRR_CAP  # max amount of irrigation (mm/ha) that can be applied in a single season

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env  # If using vectorized envs
from stable_baselines3.common.vec_env import DummyVecEnv  # Or SubprocVecEnv
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.monitor import Monitor

log_dir = "./ppo_aqualearn_logs_binary/"  # Directory for all logs
eval_log_dir = os.path.join(log_dir, "eval_logs")  # Specific subdir for eval results/best model
tensorboard_log_dir = os.path.join(log_dir, "tensorboard_logs")

os.makedirs(log_dir, exist_ok=True)
os.makedirs(eval_log_dir, exist_ok=True)
os.makedirs(tensorboard_log_dir, exist_ok=True)

train_env_config = envconfig
test_env_config = copy.deepcopy(envconfig)
test_env_config['evaluation_run'] = True

num_train_envs = 2  # Example: use multiple parallel environments for training
train_env = make_vec_env(lambda: Monitor(AquaCropEnv(train_env_config)),
                         n_envs=num_train_envs,
                         vec_env_cls=DummyVecEnv)  # Or SubprocVecEnv for heavier envs

eval_env = AquaCropEnv(test_env_config)
# Wrap with Monitor to ensure episode stats (reward, length) are recorded correctly
eval_env = Monitor(eval_env,
                   filename=os.path.join(eval_log_dir, "monitor_eval.csv"))  # Optional logging for eval episodes

eval_freq = 1000  # Evaluate every 10,000 training steps (adjust as needed)
n_eval_episodes = 10  # Run 10 episodes for evaluation (adjust as needed)

eval_callback = EvalCallback(
    eval_env=eval_env,  # The environment used for evaluation
    n_eval_episodes=n_eval_episodes,  # Number of episodes to run per evaluation
    eval_freq=max(eval_freq // num_train_envs, 1),  # How often to evaluate (steps per training env)
    log_path=eval_log_dir,  # Path to save evaluation logs and best model
    best_model_save_path=eval_log_dir,  # Explicit path for best model (often same as log_path)
    deterministic=True,  # Use deterministic actions for evaluation (usually recommended)
    render=False,  # Don't render during evaluation
    verbose=1  # Print evaluation results
)

model = PPO("MlpPolicy", train_env, verbose=1, tensorboard_log=tensorboard_log_dir)
# Or model = PPO.load(...)

total_training_timesteps = 2500000  # Example total steps

model.learn(
    total_timesteps=total_training_timesteps,
    callback=eval_callback,  # Pass the callback here! Use callback=callback_list if using multiple
    log_interval=100  # How often to log training stats (rollout/ep_rew_mean etc.) to console/TensorBoard
)

# --- Post-Training ---
# The best model based on evaluation performance is saved as 'best_model.zip' in eval_log_dir
print(f"Best model saved to: {os.path.join(eval_log_dir, 'best_model.zip')}")

# You can now load the best model for final testing or deployment
best_model = PPO.load(os.path.join(eval_log_dir, "best_model.zip"))

