import types
from stable_baselines3 import PPO
# from ppo import PPO
# from eval_policy import eval_policy
# from network import FeedForwardNN
import torch
import sys

# ------------------ MOD: comment out project-specific AquaCrop imports ------------------
# from aquacropGymEnv.aquacrop_env import AquaCropEnv, south_carolina_cotton_config
# from aquacrop.aquacrop.utils import prepare_weather, get_filepath
# ---------------------------------------------------------------------------------------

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

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure

from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback

# We'll use Gym for the quick sanity-check environment
import gym  # MOD: added gym for debug environment


def make_vec_env_from_list(envs, idx_years, log_dir=None):
    """Wrap each env in Monitor and return a DummyVecEnv.
    If log_dir is provided, Monitor will write per-env monitor files there.
    """
    callables = []
    for i, e in enumerate(envs):
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            filename = os.path.join(log_dir, f"monitor_{i}.csv")
            # ensure each callable binds its own e and filename
            callables.append((lambda env=e, fn=filename: Monitor(env, filename=fn)))
        else:
            callables.append((lambda env=e: env))
    dummy_vecs = DummyVecEnv(callables)
    # NOTE: your original code calls set_options; keep it if your DummyVecEnv has that extension.
    # It may be a project extension — if not, this call can be removed.
    env_options = [{"idx_year": idx_years[i % len(idx_years)]} for i in range(len(envs))]
    try:
        dummy_vecs.set_options(env_options)
    except Exception:
        # If DummyVecEnv doesn't support set_options, ignore — this keeps the edit minimal.
        pass
    return dummy_vecs


def train(train_envs, val_envs, hyperparameters, actor_model='', critic_model='', log_dir="logs/ppo_run"):
    print("Training (with CSV logger + Monitor wrappers)...", flush=True)

    # Configure logger to write CSV + Tensorboard + stdout
    # new_logger = configure(folder=log_dir, format_strings=["stdout", "csv"])
    number_of_training_years = hyperparameters['number_of_training_years']
    total_years = hyperparameters['total_years']
    # Make vec envs with Monitor writing into log_dir
    train_vec_env = make_vec_env_from_list(train_envs, range(number_of_training_years),  log_dir="logs/ppo_run")
    val_vec_env = make_vec_env_from_list(val_envs, range(number_of_training_years, total_years), log_dir="logs/ppo_eval")
    # create model and attach new logger
    model = PPO(policy="MlpPolicy",
                env=train_vec_env,
                learning_rate=hyperparameters.get('lr', 1e-4),
                n_steps=hyperparameters.get('max_time_steps_per_episode', 2048),
                batch_size=min(54*8, hyperparameters.get('max_time_steps_per_episode', 2048) * hyperparameters.get(
                    'episodes_per_batch', 1)),
                n_epochs=hyperparameters.get('n_updates_per_iteration', 10),
                gamma=hyperparameters.get('gamma', 0.99),
                clip_range=hyperparameters.get('clip', 0.2),
                seed=hyperparameters.get('seed', None),
                verbose=1,
                policy_kwargs=default_policy_kwargs,
                tensorboard_log=log_dir)

    #model.set_logger(new_logger)

    # (Optional) load an existing SB3 model (single file)
    if actor_model != '' and critic_model == '':
        try:
            print(f"Loading SB3 model from {actor_model} ...", flush=True)
            model = PPO.load(actor_model, env=train_vec_env)
            #model.set_logger(new_logger)
            print("Loaded SB3 model.", flush=True)
        except Exception as e:
            print(f"Could not load SB3 model {actor_model}: {e}. Training from scratch.", flush=True)

    # train
    total_timesteps = int(10_000)
    eval_callback = EvalCallback(val_vec_env, best_model_save_path='logs/ppo_eval', log_path='logs/ppo_eval', n_eval_episodes=4,  eval_freq=4800, verbose=1)

    model.learn(total_timesteps=total_timesteps, callback=eval_callback)

    # save model
    try:
        model.save(os.path.join(log_dir, "ppo_aquacrop"))
        print(f"Saved model to {os.path.join(log_dir, 'ppo_aquacrop.zip')}", flush=True)
    except Exception as e:
        print(f"Warning saving model: {e}", flush=True)

    return model


def main(args):
    hyperparameters = {
        'episodes_per_batch': 3,
        'validation_batch': 2,
        'number_of_training_years': 16,
        'total_years': 20,
        'max_time_steps_per_episode': 60,
        'gamma': 0.99,
        'n_updates_per_iteration': 2,
        'lr': 3e-4,
        'clip': 0.2,
        'seed': args.seed,
        'use_richards': args.use_richards,
        'parallel': args.parallel
    }
    use_richards = args.use_richards

    # ------------------ MOD: Comment out AquaCrop weather/config setup ------------------
    # if use_richards:
    #     weather_file_path = get_filepath('all_georgia_climate_hourly_rh.txt')
    # else:
    #     weather_file_path = get_filepath('all_georgia_climate_daily.txt')
    #
    # weather_df = prepare_weather(weather_file_path, hourly=use_richards)
    #
    # print("Setting up environment configuration...")
    # config = south_carolina_cotton_config.copy()
    # config['gendf'] = weather_df
    # config['use_richards'] = use_richards
    # ------------------------------------------------------------------------------------

    print("Creating environment instances...")
    train_envs = []
    val_envs = []

    # ------------------ MOD: create Gym environments for quick sanity check ------------------
    # Replace AquaCropEnv instances with a simple Gym env (CartPole-v1) so we can verify the DRL pipeline.
    for i in range(hyperparameters['episodes_per_batch']):
        env = gym.make('CartPole-v1')
        train_envs.append(env)

    for i in range(hyperparameters['validation_batch']):
        env = gym.make('CartPole-v1')
        val_envs.append(env)
    # -----------------------------------------------------------------------------------------

    # Train or test, depending on the mode specified
    if args.mode == 'train':
        train(train_envs=train_envs, val_envs=val_envs, hyperparameters=hyperparameters, actor_model=args.actor_model, critic_model=args.critic_model)
    else:
        # You can add eval/test logic here if desired. For now we do nothing in non-train mode.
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
