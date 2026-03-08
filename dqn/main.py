from dqn import DQN
from dqn_p import DQN as DQN_P
from network import QNetwork
import torch
from aquacropGymEnv.aquacrop_env import AquaCropEnv, south_carolina_cotton_config
from aquacrop.aquacrop.utils import prepare_weather, get_filepath
import argparse
import json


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


def train(train_envs, test_envs, hyperparameters, qnet_model):
    print(f"Training", flush=True)
    if hyperparameters["parallel"]:
        model = DQN_P(qnetwork=QNetwork, train_envs=train_envs, test_envs=test_envs, **hyperparameters)
    else:
        model = DQN(qnetwork=QNetwork, train_envs=train_envs, test_envs=test_envs, **hyperparameters)

    if qnet_model != '':
        print(f'Loading in {qnet_model}', flush=True)
        model.q_network.load_state_dict(torch.load(qnet_model))
        print("Models loaded successfully.", flush=True)
    else:
        print(f'Training from scratch.', flush=True)

    model.learn(total_time_steps=hyperparameters['train_time_steps'])


def get_ga_policy(policy_path):
    with open(policy_path, 'r') as f:
        ga_results = json.load(f)
    policy = ga_results['best_policy']
    return policy


def main(args):
    if args.n_step_td < 1:
        raise ValueError("--n_step_td must be >= 1")

    hyperparameters = {
        'train_time_steps': args.train_time_steps,
        'train_envs_per_batch': args.train_envs_per_batch,
        'val_envs_n': args.val_envs_n,
        'start_time_steps': args.start_time_steps,
        'target_network_frequency': args.target_network_frequency,
        'number_of_training_years': args.number_of_training_years,
        'total_years': args.total_years,
        'gamma': args.gamma,
        'train_frequency': args.train_frequency,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'exploration_fraction': args.exploration_fraction,
        'start_epsilon': args.start_epsilon,
        'end_epsilon': args.end_epsilon,
        'tau': args.tau,
        'save_freq': args.save_freq,
        'max_grad_norm': args.max_grad_norm,
        'n_step_td': args.n_step_td,
        'seed': args.seed,
        'use_richards': args.use_richards,
        'parallel': args.parallel,
        'days_to_irr': args.days_to_irr,
        'log_results': args.log_results,
        'buffer_size': args.buffer_size,
        'expert_actions_prob_init': args.expert_actions_prob_init,
        'expert_actions_controller': args.expert_actions_controller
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
    config['days_to_irr'] = args.days_to_irr
    config['normalize_reward'] = args.normalize_reward

    if args.ga_policy_path:
        hyperparameters["ga_policy"] = get_ga_policy(args.ga_policy_path)
        hyperparameters["use_behavior_cloning"] = True

    print("Creating AquaCrop environment...")
    train_envs = []
    test_envs = []
    for i in range(hyperparameters['train_envs_per_batch']):
        train_envs.append(AquaCropEnv(config))

    for i in range(hyperparameters['val_envs_n']):
        test_envs.append(AquaCropEnv(config))

    # Train or test, depending on the mode specified
    if args.mode == 'train':
        train(train_envs=train_envs, test_envs=test_envs, hyperparameters=hyperparameters,
              qnet_model=args.qnet_model)
    else:
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # mode, actor_model, critic_model, seed
    parser.add_argument("--mode", type=str, required=False, default='train')
    parser.add_argument("--qnet_model", type=str, required=False, default='')
    parser.add_argument("--seed", type=int, required=False, default=78)
    parser.add_argument("--use_richards", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--parallel", type=str_to_bool, required=False, metavar='{true/false}', default=True)
    parser.add_argument("--log_results", type=str_to_bool, required=False, metavar='{true/false}', default=True)
    parser.add_argument("--action_set", type=str, required=False, default='binary')
    parser.add_argument("--train_time_steps", type=int, required=False, default=40_000)
    parser.add_argument("--train_envs_per_batch", type=int, required=False, default=16)
    parser.add_argument("--val_envs_n", type=int, required=False, default=5)
    parser.add_argument("--number_of_training_years", type=int, required=False, default=16)
    parser.add_argument("--total_years", type=int, required=False, default=21)
    parser.add_argument("--batch_size", type=int, required=False, default=128)
    parser.add_argument("--days_to_irr", type=int, required=False, default=3)
    parser.add_argument("--start_time_steps", type=int, required=False, default=1000)
    parser.add_argument("--train_frequency", type=int, required=False, default=16)
    parser.add_argument("--target_network_frequency", type=int, required=False, default=1)
    parser.add_argument("--save_freq", type=int, required=False, default=10)
    parser.add_argument("--gamma", type=float, required=False, default=0.999)
    parser.add_argument("--start_epsilon", type=float, required=False, default=1.0)
    parser.add_argument("--end_epsilon", type=float, required=False, default=0.25)
    parser.add_argument("--exploration_fraction", type=float, required=False, default=0.8)
    parser.add_argument("--tau", type=float, required=False, default=0.005)
    parser.add_argument("--lr", type=float, required=False, default=1.0e-04)
    parser.add_argument("--max_grad_norm", type=float, required=False, default=0.5)
    parser.add_argument("--n_step_td", type=int, required=False, default=60)
    parser.add_argument("--buffer_size", type=int, required=False, default=100000)
    parser.add_argument("--normalize_reward", type=str_to_bool, required=False, metavar='{true/false}', default=True)
    parser.add_argument("--ga_policy_path", type=str, required=False, default='101_d3_de_best_policy.json')
    parser.add_argument("--expert_actions_controller", type=float, required=False, default=0.9999)
    parser.add_argument("--expert_actions_prob_init", type=float, required=False, default=0.5)
    args = parser.parse_args()
    main(args)
