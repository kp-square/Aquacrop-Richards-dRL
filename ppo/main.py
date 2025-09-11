import types

from ppo import PPO
from eval_policy import eval_policy
from network import FeedForwardNN
import torch
import sys
from aquacropGymEnv.aquacrop_env import AquaCropEnv, south_carolina_cotton_config
from aquacrop.aquacrop.utils import prepare_weather, get_filepath
import argparse


def train(env, hyperparameters, actor_model, critic_model):
    print(f"Training", flush=True)

    model = PPO(policy_class=FeedForwardNN, env=env, **hyperparameters)

    if actor_model != '' and critic_model != '':
        print(f'Loading in {actor_model} and {critic_model}...', flush=True)
        model.actor.load_state_dict(torch.load(actor_model))
        model.critic.load_state_dict(torch.load(critic_model))
        print("Models loaded successfully.", flush=True)

    elif actor_model != '' or critic_model != '':
        print('Error: either specify both models or none at all!')
        sys.exit(0)

    else:
        print(f'Training from scratch.', flush=True)

    model.learn(total_time_steps=1_000_000)


def test(env, actor_model):
    print(f'Testing {actor_model}', flush=True)

    if actor_model == '':
        print("No model file specified. Exiting...", flush=True)
        sys.exit(0)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    policy = FeedForwardNN(obs_dim, act_dim)

    policy.load_state_dict(torch.load(actor_model))

    eval_policy(policy=policy, env=env)


def main(args):
    hyperparameters = {
        'time_steps_per_batch': 75,
        'max_time_steps_per_episode': 25,
        'gamma': 0.99,
        'n_updates_per_iteration': 10,
        'lr': 3e-4,
        'clip': 0.2
    }
    use_richards = False

    if use_richards:
        weather_file_path = get_filepath('georgia_climate_hourly_rh.txt')
    else:
        weather_file_path = get_filepath('georgia_climate_daily.txt')

    weather_df = prepare_weather(weather_file_path, hourly=use_richards)

    print("Setting up environment configuration...")
    config = south_carolina_cotton_config.copy()
    config['gendf'] = weather_df
    config['use_richards'] = use_richards

    print("Creating AquaCrop environment...")
    env = AquaCropEnv(config)

    # Train or test, depending on the mode specified
    if args.mode == 'train':
        train(env=env, hyperparameters=hyperparameters, actor_model=args.actor_model, critic_model=args.critic_model)
    else:
        test(env=env, actor_model=args.actor_model)


if __name__ == '__main__':
    args = {'mode': 'train', 'actor_model': '', 'critic_model': ''}
    args = types.SimpleNamespace(**args)
    main(args)
