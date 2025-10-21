import types

from mbdqn import MBDQN
from network import QNetwork
import torch
import sys
from aquacropGymEnv.aquacrop_env import AquaCropEnv, south_carolina_cotton_config
from aquacrop.aquacrop.utils import prepare_weather, get_filepath
import argparse
import gymnasium as gym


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


def train(train_envs, val_envs, hyperparameters, qnet_model):
    print(f"Training", flush=True)
    model = MBDQN(qnetwork=QNetwork, train_envs=train_envs, val_envs=val_envs, **hyperparameters)

    if qnet_model != '':
        print(f'Loading in {qnet_model}', flush=True)
        model.q_network.load_state_dict(torch.load(qnet_model))
        print("Models loaded successfully.", flush=True)
    else:
        print(f'Training from scratch.', flush=True)

    model.learn(total_time_steps=50_000)


def main(args):
    hyperparameters = {
        'train_envs_per_batch': 16,
        'val_envs_n': 4,
        'start_time_steps': 800,
        'target_network_frequency': 256,
        'number_of_training_years': 16,
        'total_years': 20,
        'gamma': 0.99,
        'train_frequency': 64,
        'batch_size': 512,
        'lr': 1.0e-04,
        'epsilon': 0.5,
        'tau': 0.001,
        'ent_coef': 4.50e-04,
        'seed': args.seed,
        'use_richards': args.use_richards,
        'parallel': args.parallel
    }
    use_richards = args.use_richards
    action_set = args.action_set
    assert(action_set in ['depth', 'binary', 'depth_discreet'])

    if use_richards:
        weather_file_path = get_filepath('all_georgia_climate_hourly_rh.txt')
    else:
        weather_file_path = get_filepath('all_georgia_climate_daily.txt')

    weather_df = prepare_weather(weather_file_path, hourly=use_richards)

    print("Setting up environment configuration...")
    config = south_carolina_cotton_config.copy()
    config['gendf'] = weather_df
    config['use_richards'] = use_richards
    config['action_set'] = action_set
    config['get_weather_obs'] = True

    print("Creating AquaCrop environment...")
    train_envs = []
    for i in range(hyperparameters['train_envs_per_batch']):
        train_envs.append(AquaCropEnv(config))

    val_envs = []
    for i in range(hyperparameters['val_envs_n']):
        val_envs.append(AquaCropEnv(config))

    # Train or test, depending on the mode specified
    if args.mode == 'train':
        train(train_envs=train_envs, val_envs=val_envs, hyperparameters=hyperparameters,
              qnet_model=args.qnet_model)
    else:
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # mode, actor_model, critic_model, seed
    parser.add_argument("--mode", type=str, required=False, default='train')
    parser.add_argument("--qnet_model", type=str, required=False, default='')
    parser.add_argument("--seed", type=int, required=False, default=67)
    parser.add_argument("--use_richards", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--parallel", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--action_set", type=str, required=False, default='binary')
    args = parser.parse_args()
    main(args)
