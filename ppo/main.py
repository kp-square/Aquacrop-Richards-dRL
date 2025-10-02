import types

from ppo import PPO
from eval_policy import eval_policy
from network import ActorFeedForwardContNN, CriticFeedForwardNN, ActorFeedForwardDiscreteNN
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


def train(train_envs, val_envs, hyperparameters, actor_model, critic_model):
    print(f"Training", flush=True)
    action_space_type = 'Box' if type(train_envs[0].action_space) is gym.spaces.Box else 'Discrete'
    if action_space_type == 'Discrete':
        model = PPO(policy_class=ActorFeedForwardDiscreteNN, critic_class=CriticFeedForwardNN,
                    train_envs=train_envs, val_envs=val_envs, **hyperparameters)
    else:
        model = PPO(policy_class=ActorFeedForwardContNN, critic_class=CriticFeedForwardNN,
                    train_envs=train_envs, val_envs=val_envs, **hyperparameters)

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

    model.learn(total_time_steps=2_000_000)


def test(train_envs, val_envs, actor_model):
    print(f'Testing {actor_model}', flush=True)

    if actor_model == '':
        print("No model file specified. Exiting...", flush=True)
        sys.exit(0)

    env = train_envs[0]

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    policy = ActorFeedForwardContNN(obs_dim, act_dim)

    policy.load_state_dict(torch.load(actor_model))

    eval_policy(policy=policy, env=env)


def main(args):
    hyperparameters = {
        'train_envs_per_batch': 16,
        'val_envs_n': 4,
        'max_time_steps_per_episode': 30,
        'number_of_training_years': 16,
        'total_years': 20,
        'gamma': 0.99,
        'n_updates_per_iteration': 10,
        'batch_size': 8,
        'lr': 1.0e-04,
        'clip': 0.23,
        'lamda': 0.98,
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
              actor_model=args.actor_model, critic_model=args.critic_model)
    else:
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # mode, actor_model, critic_model, seed
    parser.add_argument("--mode", type=str, required=False, default='train')
    parser.add_argument("--actor_model", type=str, required=False, default='')
    parser.add_argument("--critic_model", type=str, required=False, default='')
    parser.add_argument("--seed", type=int, required=False, default=66)
    parser.add_argument("--use_richards", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--parallel", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--action_set", type=str, required=False, default='binary')
    args = parser.parse_args()
    main(args)
