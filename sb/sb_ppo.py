import types
from stable_baselines3 import PPO
# from ppo import PPO
# from eval_policy import eval_policy
# from network import FeedForwardNN
import torch
import sys
from aquacropGymEnv.aquacrop_env import AquaCropEnv, south_carolina_cotton_config
from aquacrop.aquacrop.utils import prepare_weather, get_filepath
import argparse
import sys
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.evaluation import evaluate_policy

# If you want to tune the policy network architecture, change policy_kwargs.
# Here we use a simple 2-layer MLP for both actor (pi) and critic (vf).
default_policy_kwargs = dict(net_arch=[dict(pi=[64, 64], vf=[64, 64])])

import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback


class RewardLoggingCallback(BaseCallback):
    def __init__(self, agent_name, output_dir, verbose=0, num_intervals=100):
        super(RewardLoggingCallback, self).__init__(verbose)
        self.agent_name = agent_name
        self.output_dir = output_dir
        self.num_intervals = num_intervals
        self.episode_rewards = []
        self.current_episode_rewards = []
        self.total_steps = 0

    def _on_step(self) -> bool:
        reward = self.locals['rewards'][0]
        self.current_episode_rewards.append(reward)
        self.total_steps += 1

        if 'dones' in self.locals and any(self.locals['dones']):
            total_reward = np.sum(self.current_episode_rewards)
            self.episode_rewards.append(total_reward)
            self.current_episode_rewards = []
        return True

    def _on_training_end(self):
        if self.episode_rewards:
            final_mean_reward = np.mean(self.episode_rewards)
            final_std_reward = np.std(self.episode_rewards)
            print(f"Training finished for {self.agent_name}. Final mean reward: {final_mean_reward}, Final reward std: {final_std_reward}")
        self.plot_rewards()

    def plot_rewards(self):
        rewards = np.array(self.episode_rewards)
        if len(rewards) >= self.num_intervals:
            interval_size = len(rewards) // self.num_intervals
            avg_rewards = np.array([
                np.mean(rewards[i * interval_size:(i + 1) * interval_size])
                for i in range(self.num_intervals)
            ])
            x = np.arange(self.num_intervals) * interval_size
            plt.figure(figsize=(10, 5))
            plt.plot(x, avg_rewards, marker='o')
            plt.xlabel('Episodes')
            plt.ylabel('Average Total Reward')
            plt.grid(True)
            plt.savefig(os.path.join(self.output_dir, f'reward_plot_{self.agent_name}.png'), format='png', dpi=300)
            plt.close()
        else:
            x = np.arange(len(rewards))
            plt.figure(figsize=(10, 5))
            plt.plot(x, rewards, marker='o')
            plt.xlabel('Episodes')
            plt.ylabel('Total Reward')
            plt.grid(True)
            plt.savefig(os.path.join(self.output_dir, f'reward_plot_{self.agent_name}.png'), format='png', dpi=300)
            plt.close()


def make_vec_env_from_list(envs, idx_years, log_dir=None):
    """Wrap each env in Monitor and return a DummyVecEnv.
    If log_dir is provided, Monitor will write per-env monitor files there.
    """
    train_env = DummyVecEnv([lambda e=env: Monitor(e) for env in envs])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True)
    #env_options = [{"idx_year": idx_years[i % len(idx_years)]} for i in range(len(envs))]
    #train_env.set_options(env_options)
    return train_env


def train(train_envs, val_envs, hyperparameters, actor_model='', critic_model='', log_dir="logs/ppo_run"):
    print("Training (with CSV logger + Monitor wrappers)...", flush=True)

    # Configure logger to write CSV + Tensorboard + stdout
    # new_logger = configure(folder=log_dir, format_strings=["stdout", "csv"])
    number_of_training_years = hyperparameters['number_of_training_years']
    total_years = hyperparameters['total_years']

    train_timesteps = hyperparameters['train_timesteps']

    model_name = f"ppo_model_{train_timesteps}"
    log_dir = os.path.join("logs/ppo_run", f"tensorboard_logs_{train_timesteps}")
    os.makedirs(log_dir, exist_ok=True)
    # Make vec envs with Monitor writing into log_dir
    train_vec_env = make_vec_env_from_list(train_envs, range(number_of_training_years),  log_dir="logs/ppo_run")
    # val_vec_env = make_vec_env_from_list(val_envs, range(number_of_training_years, total_years), log_dir="logs/ppo_eval")

    ppo_reward_logging_callback = RewardLoggingCallback(
        agent_name=model_name,
        output_dir=log_dir,
        num_intervals=100
    )

    # create model and attach new logger
    model = PPO(policy="MlpPolicy",
                env=train_vec_env,
                learning_rate=hyperparameters.get('lr', 1e-4),
                n_steps=hyperparameters.get('max_time_steps', 1024),
                batch_size=512,
                n_epochs=hyperparameters.get('n_updates_per_iteration', 10),
                gamma=hyperparameters.get('gamma', 0.99),
                clip_range=hyperparameters.get('clip', 0.2),
                seed=hyperparameters.get('seed', None),
                verbose=1,
                ent_coef=hyperparameters.get('ent_coef', 4.50e-04),
                tensorboard_log=log_dir)

    # (Optional) load an existing SB3 model (single file)
    if actor_model != '' and critic_model == '':
        try:
            print(f"Loading SB3 model from {actor_model} ...", flush=True)
            model = PPO.load(actor_model, env=train_vec_env)
            print("Loaded SB3 model.", flush=True)
        except Exception as e:
            print(f"Could not load SB3 model {actor_model}: {e}. Training from scratch.", flush=True)

    model.learn(total_timesteps=train_timesteps, callback=ppo_reward_logging_callback)

    # save model
    try:
        model.save(os.path.join(log_dir, "ppo_aquacrop"))
        print(f"Saved model to {os.path.join(log_dir, 'ppo_aquacrop.zip')}", flush=True)
    except Exception as e:
        print(f"Warning saving model: {e}", flush=True)

    return model


def main(args):
    hyperparameters = {
        'episodes_per_batch': 2,
        'validation_batch': 2,
        'number_of_training_years': 16,
        'total_years': 20,
        'max_time_steps': 64,
        'gamma': 0.99,
        'n_updates_per_iteration': 10,
        'lr': 3e-4,
        'clip': 0.2,
        'seed': args.seed,
        'use_richards': args.use_richards,
        'parallel': args.parallel,
        'train_timesteps': 50000
    }
    use_richards = args.use_richards

    if use_richards:
        weather_file_path = get_filepath('all_georgia_climate_hourly_rh.txt')
    else:
        weather_file_path = get_filepath('all_georgia_climate_daily.txt')

    weather_df = prepare_weather(weather_file_path, hourly=use_richards)

    print("Setting up environment configuration...")
    config = south_carolina_cotton_config.copy()
    config['gendf'] = weather_df
    config['use_richards'] = use_richards

    print("Creating AquaCrop environment instances...")
    train_envs = []
    for i in range(hyperparameters['episodes_per_batch']):
        train_envs.append(AquaCropEnv(config))

    val_envs = []
    for i in range(hyperparameters['validation_batch']):
        val_envs.append(AquaCropEnv(config))


    # Train or test, depending on the mode specified
    if args.mode == 'train':
        train(train_envs=train_envs, val_envs=val_envs, hyperparameters=hyperparameters, actor_model=args.actor_model, critic_model=args.critic_model)
    else:
        pass


def str_to_bool(value: str) -> bool:
    """Converts a string representation of truth to True or False."""
    if isinstance(value, bool):  # If already a bool, return it
        return value
    if value.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif value.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError(f"'{value}' is not a valid boolean value. Use 'true' or 'false'.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # mode, actor_model, critic_model, seed
    parser.add_argument("--mode", type=str, required=False, default='train')
    parser.add_argument("--actor_model", type=str, required=False, default='')
    parser.add_argument("--critic_model", type=str, required=False, default='')
    parser.add_argument("--seed", type=int, required=False, default=42)
    parser.add_argument("--use_richards", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--parallel", type=str_to_bool, required=False, metavar='{true/false}', default=True)
    args = parser.parse_args()
    main(args)
