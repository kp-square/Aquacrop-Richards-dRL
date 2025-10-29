import argparse
import torch
import gymnasium as gym

from dqn import DQN
from network import QNetwork


def str_to_bool(value: str) -> bool:
    """Converts a string representation of truth to True or False."""
    if isinstance(value, bool):
        return value
    if value.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif value.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError(f"'{value}' is not a valid boolean value. Use 'true' or 'false'.")


def train(train_envs, val_envs, hyperparameters, qnet_model):
    print("Training", flush=True)
    model = DQN(qnetwork=QNetwork, train_envs=train_envs, val_envs=val_envs, **hyperparameters)

    if qnet_model != '':
        print(f'Loading in {qnet_model}', flush=True)
        model.q_network.load_state_dict(torch.load(qnet_model))
        print("Models loaded successfully.", flush=True)
    else:
        print('Training from scratch.', flush=True)

    model.learn(total_time_steps=300_000)


def main(args):
    hyperparameters = {
        'train_envs_per_batch': 16,
        'val_envs_n': 5,
        'start_time_steps': 5000,
        'target_network_frequency': 512,
        'number_of_training_years': 16,
        'total_years': 21,
        'gamma': 0.99,
        'exploration_fraction': 0.5,
        'train_frequency': 16,
        'batch_size': 512,
        'lr': 1e-03,
        'tau': 1.0,
        'seed': args.seed,
        'parallel': args.parallel
    }

    env_name = args.env_name or "CartPole-v1"
    print(f"Creating {env_name} environments...")

    train_envs = []
    for i in range(hyperparameters['train_envs_per_batch']):
        env = gym.make(env_name)
        # set per-env seed for reproducibility
        try:
            env.reset(seed=args.seed + i)
        except TypeError:
            # older gym versions may not accept seed in reset; ignore in that case
            pass
        try:
            env.action_space.seed(args.seed + i)
        except Exception:
            pass
        train_envs.append(env)

    val_envs = []
    for i in range(hyperparameters['val_envs_n']):
        env = gym.make(env_name)
        try:
            env.reset(seed=args.seed + 1000 + i)
        except TypeError:
            pass
        try:
            env.action_space.seed(args.seed + 1000 + i)
        except Exception:
            pass
        val_envs.append(env)

    if args.mode == 'train':
        train(train_envs=train_envs, val_envs=val_envs, hyperparameters=hyperparameters,
              qnet_model=args.qnet_model)
    else:
        # you can implement evaluation/test mode here if needed
        print("Mode not set to 'train' — nothing to do.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=False, default='train')
    parser.add_argument("--qnet_model", type=str, required=False, default='')
    parser.add_argument("--seed", type=int, required=False, default=70)
    parser.add_argument("--parallel", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--env_name", type=str, required=False, default='CartPole-v1')
    args = parser.parse_args()
    main(args)
