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

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure

from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback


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
    env_options = [{"idx_year": idx_years[i % len(idx_years)]} for i in range(len(envs))]
    dummy_vecs.set_options(env_options)
    return dummy_vecs


def train(train_envs, val_envs, hyperparameters, actor_model='', critic_model='', log_dir="logs/ppo_run"):
    print("Training (with CSV logger + Monitor wrappers)...", flush=True)

    # Configure logger to write CSV + Tensorboard + stdout
    new_logger = configure(folder=log_dir, format_strings=["stdout", "csv", "tensorboard"])
    number_of_training_years = hyperparameters['number_of_training_years']
    total_years = hyperparameters['total_years']
    # Make vec envs with Monitor writing into log_dir
    train_vec_env = make_vec_env_from_list(train_envs, range(number_of_training_years),  log_dir="logs/ppo_run")
    val_vec_env = make_vec_env_from_list(val_envs, range(number_of_training_years, total_years), log_dir="logs/ppo_eval")
    # create model and attach new logger
    model = PPO(policy="MlpPolicy",
                env=train_vec_env,
                learning_rate=hyperparameters.get('lr', 3e-4),
                n_steps=hyperparameters.get('max_time_steps_per_episode', 2048),
                batch_size=min(168, hyperparameters.get('max_time_steps_per_episode', 2048) * hyperparameters.get(
                    'episodes_per_batch', 1)),
                n_epochs=hyperparameters.get('n_updates_per_iteration', 10),
                gamma=hyperparameters.get('gamma', 0.99),
                clip_range=hyperparameters.get('clip', 0.2),
                seed=hyperparameters.get('seed', None),
                verbose=1,
                policy_kwargs=default_policy_kwargs)

    model.set_logger(new_logger)

    # (Optional) load an existing SB3 model (single file)
    if actor_model != '' and critic_model == '':
        try:
            print(f"Loading SB3 model from {actor_model} ...", flush=True)
            model = PPO.load(actor_model, env=train_vec_env)
            model.set_logger(new_logger)
            print("Loaded SB3 model.", flush=True)
        except Exception as e:
            print(f"Could not load SB3 model {actor_model}: {e}. Training from scratch.", flush=True)

    # train

    total_timesteps = int(10_000)
    eval_callback = EvalCallback(val_vec_env, best_model_save_path='logs/ppo_eval', log_path='logs/ppo_eval', n_eval_episodes=4, eval_freq=600, verbose=1)

    model.learn(total_timesteps=total_timesteps, callback=eval_callback)

    # save model
    try:
        model.save(os.path.join(log_dir, "ppo_aquacrop"))
        print(f"Saved model to {os.path.join(log_dir, 'ppo_aquacrop.zip')}", flush=True)
    except Exception as e:
        print(f"Warning saving model: {e}", flush=True)

    # After training, create the plots
    plot_training_logs(log_dir)

    return model


def plot_training_logs(log_dir):
    """Plot reward and loss graphs from SB3 Monitor CSVs and logger progress.csv.

    - Reward plot: aggregates monitor_*.csv files (each has per-episode rows).
    - Loss plot: reads progress.csv and plots any columns that look like losses.
    """
    # 1) Episode reward plot (from monitor_*.csv)
    monitor_files = sorted(glob.glob(os.path.join(log_dir, "monitor_*.csv")))
    if not monitor_files:
        print("No monitor files found in", log_dir)
    else:
        ep_frames = []
        for mf in monitor_files:
            try:
                # Monitor files often contain header lines starting with '#'
                df = pd.read_csv(mf, comment="#", header=None)
                # SB3 Monitor default layout: r, l, t
                # If headerless, name columns accordingly
                if df.shape[1] >= 3:
                    df = df.iloc[:, :3]
                    df.columns = ["r", "l", "t"]
                else:
                    df.columns = ["r", "l", "t"][: df.shape[1]]
                ep_frames.append(df[["r", "l", "t"]])
            except Exception as e:
                print(f"Failed to read {mf}: {e}")

        if ep_frames:
            all_eps = pd.concat(ep_frames, ignore_index=True)
            all_eps.reset_index(inplace=True)
            all_eps.rename(columns={"index": "episode"}, inplace=True)

            plt.figure()
            plt.plot(all_eps["episode"], all_eps["r"], marker='.', linewidth=0.8)
            plt.xlabel("Episode")
            plt.ylabel("Episode reward (r)")
            plt.title("Episode reward vs episode")
            reward_png = os.path.join(log_dir, "episode_reward.png")
            plt.savefig(reward_png, bbox_inches='tight')
            print("Saved episode reward plot to", reward_png)
            plt.show()

    # 2) Loss plot (from progress.csv created by CSV logger)
    progress_path = os.path.join(log_dir, "progress.csv")
    if not os.path.exists(progress_path):
        print("No progress.csv found in", log_dir, "- cannot plot losses.")
        return

    try:
        progress = pd.read_csv(progress_path)
    except Exception as e:
        print("Failed to read progress.csv:", e)
        return

    # Heuristically find loss-like columns (value loss / policy loss / entropy loss / pg_loss)
    loss_candidates = [c for c in progress.columns if
                       any(k in c.lower() for k in ["loss", "policy", "value", "entropy", "pg", "policy_gradient"])]
    # Filter out non-loss columns like 'policy/learning_rate' by selecting ones containing 'loss' or specific names
    loss_cols = [c for c in loss_candidates if
                 "loss" in c.lower() or "policy_gradient" in c.lower() or "entropy_loss" in c.lower() or "policy" in c.lower() and (
                             "loss" in c.lower() or "gradient" in c.lower()) or "value" in c.lower()]

    # Deduplicate while preserving order
    seen = set()
    loss_cols = [x for x in loss_cols if not (x in seen or seen.add(x))]

    if not loss_cols:
        # fallback: find any numeric columns that are not 'time/total_timesteps' or 'episodes'
        possible = [c for c in progress.columns if
                    pd.api.types.is_numeric_dtype(progress[c]) and c not in ["time/total_timesteps", "time/steps"]]
        print("No obvious loss columns found. Available numeric columns:", possible)
        print("Try inspecting progress.csv manually to locate loss columns.")
        return

    # Plot each loss-like column on the same figure (separate lines)
    plt.figure()
    x_axis = None
    if "time/total_timesteps" in progress.columns:
        x_axis = progress["time/total_timesteps"]
    elif "time/steps" in progress.columns:
        x_axis = progress["time/steps"]
    else:
        x_axis = range(len(progress))

    for col in loss_cols:
        try:
            plt.plot(x_axis, progress[col], linewidth=0.8, label=col)
        except Exception:
            pass

    plt.xlabel("Training step")
    plt.ylabel("Loss / metric")
    plt.title("Training losses / metrics over time")
    plt.legend(loc="upper right", fontsize="small")
    loss_png = os.path.join(log_dir, "training_losses.png")
    plt.savefig(loss_png, bbox_inches='tight')
    print("Saved loss plot to", loss_png)
    plt.show()


def test(envs, actor_model):
    print(f"Testing {actor_model}", flush=True)

    if actor_model == '':
        print("No model file specified. Exiting...", flush=True)
        sys.exit(0)

    vec_env = make_vec_env_from_list(envs)

    # Load SB3 model (expects a saved PPO .zip file from SB3)
    try:
        model = PPO.load(actor_model, env=vec_env)
    except Exception as e:
        print(f"Failed to load SB3 model from {actor_model}: {e}", flush=True)
        sys.exit(1)

    # Evaluate policy for several episodes
    # evaluate_policy returns (mean_reward, std_reward)
    mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=10, deterministic=True)
    print(f"Evaluation over 10 episodes — mean_reward: {mean_reward:.3f} +/- {std_reward:.3f}", flush=True)

    # If you have a custom eval_policy(...) function you prefer, you can call:
    # eval_policy(policy=model.policy, env=vec_env.envs[0])


def main(args):
    hyperparameters = {
        'episodes_per_batch': 16,
        'validation_batch': 5,
        'number_of_training_years': 16,
        'total_years': 20,
        'max_time_steps_per_episode': 60,
        'gamma': 0.99,
        'n_updates_per_iteration': 5,
        'lr': 3e-4,
        'clip': 0.2,
        'seed': args.seed,
        'use_richards': args.use_richards,
        'parallel': args.parallel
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
