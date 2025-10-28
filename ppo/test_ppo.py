import argparse
import torch
import gymnasium as gym

from ppo import PPO
from eval_policy import eval_policy
from network import ActorFeedForwardContNN, CriticFeedForwardNN, ActorFeedForwardDiscreteNN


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
    train_time_steps = hyperparameters['train_time_steps']
    mean_reward = model.learn(total_time_steps=train_time_steps)
    return mean_reward


def main(args):
    hyperparameters = {
        'train_time_steps': 200_000,
        'train_envs_per_batch': 4,
        'val_envs_n': 5,
        'max_time_steps_per_episode': 500,
        'number_of_training_years': 16,
        'total_years': 21,
        'gamma': 0.99,
        'n_updates_per_iteration': 5,
        'batch_size': 2,
        'lr': 1.0e-03,
        'clip': 0.2,
        'lamda': 0.99,
        'ent_coef': 0.001,
        'seed': args.seed,
        'parallel': args.parallel
    }
    action_set = args.action_set
    assert (action_set in ['depth', 'binary', 'depth_discreet'])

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
              actor_model=args.actor_model, critic_model=args.critic_model)
    else:
        # you can implement evaluation/test mode here if needed
        print("Mode not set to 'train' — nothing to do.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=False, default='train')
    parser.add_argument("--actor_model", type=str, required=False, default='')
    parser.add_argument("--critic_model", type=str, required=False, default='')
    parser.add_argument("--seed", type=int, required=False, default=70)
    parser.add_argument("--parallel", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--action_set", type=str, required=False, default='binary')
    parser.add_argument("--env_name", type=str, required=False, default='CartPole-v1')
    args = parser.parse_args()
    main(args)
