from .ppo import PPO
from .network import ActorFeedForwardContNN, CriticFeedForwardNN, ActorFeedForwardDiscreteNN
import torch
import sys
from aquacropGymEnv.aquacrop_env import AquaCropEnv, south_carolina_cotton_config
from aquacrop.aquacrop.utils import prepare_weather, get_filepath
from aquacrop.simulation_script import load_field_object, define_soil_texture
import argparse
import gymnasium as gym
import optuna
import numpy as np
import json
from aquacrop.dataset.dataobjects import *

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

def load_field_texture(sirp_id, treatment_id, use_richards):
    obj = load_field_object(sirp_id, treatment_id, 2019, 'cotton')
    if not obj:
        raise ValueError('Field not found')
    types, depths, sand, silt, clay = define_soil_texture(obj, use_richards)
    texture = {
        'soil_types': types,
        'depths': depths,
        'sand': sand,
        'silt': silt,
        'clay': clay
    }
    return texture

def objective(trial, args, envs):
    print(f"\n--- Starting Trial {trial.number} ---")
    # Define the search space for the hyperparameters we want to tune.
    # Optuna will suggest a value for each hyperparameter in each trial.
    suggested_hyperparameters = {
        'update_epochs': trial.suggest_int('update_epochs', 4, 12, step=2),
        'lr': trial.suggest_float('lr', 1e-5, 5e-4, log=True),
        'critic_lr': trial.suggest_float('critic_lr', 1e-5, 1e-3, log=True),
        'batch_size': trial.suggest_categorical('batch_size', [32, 64]),
        'ent_coef': trial.suggest_categorical('ent_coef', [0.02, 0.05, 0.1, 0.15]),
    }

    base_hyperparameters = {
        'train_time_steps': args.train_time_steps,
        'train_envs_per_batch': args.train_envs_per_batch,
        'val_envs_n': 5,
        'max_time_steps_per_episode': 200,
        'number_of_training_years': 16,
        'total_years': 21,
        'gamma': args.gamma,
        'update_epochs': args.update_epochs,
        'batch_size': args.batch_size,
        'lr': args.actor_lr,
        'critic_lr': args.critic_lr,
        'clip': args.clip,
        'lamda': args.gae_lambda,
        'ent_coef': args.ent_coef,
        'seed': args.seed,
        'use_richards': args.use_richards,
        'parallel': args.parallel,
        'days_to_irr': args.days_to_irr,
        'finetune': args.finetune,
        'log_results': args.log_results
    }

    hyperparameters = {**base_hyperparameters, **suggested_hyperparameters}

    try:
        final_mean_reward = train(train_envs=envs, hyperparameters=hyperparameters,
                                  actor_model=args.actor_model,
                                  critic_model=args.critic_model, eval_on_base_policy=False, trial=trial)
    except optuna.exceptions.TrialPruned:
        raise optuna.exceptions.TrialPruned()

    return final_mean_reward


def optimize(args):
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=20_000, n_min_trials=5)
    study = optuna.create_study(direction="maximize", pruner=pruner)
    use_richards = args.use_richards
    action_set = args.action_set
    if use_richards:
        weather_file_path = get_filepath('all_georgia_climate_hourly_rh.txt')
    else:
        weather_file_path = get_filepath('all_georgia_climate_daily.txt')
    weather_df = prepare_weather(weather_file_path, hourly=use_richards)

    config = south_carolina_cotton_config.copy()
    config['gendf'] = weather_df
    config['use_richards'] = use_richards
    config['action_set'] = action_set
    config['days_to_irr'] = args.days_to_irr
    config['normalize_reward'] = True

    envs = []
    for i in range(args.train_envs_per_batch):
        envs.append(AquaCropEnv(config))

    study.optimize(lambda trial: objective(trial, args, envs), n_trials=args.n_trials)
    print("\n\n--- Optimization Finished ---")
    print(f"Number of finished trials: {len(study.trials)}")

    print("Best trial:")
    best_trial = study.best_trial

    print(f"  Value (Maximized Mean Reward): {best_trial.value:.4f}")

    print("  Best Hyperparameters:")
    for key, value in best_trial.params.items():
        print(f"    {key}: {value}")

def train(train_envs, hyperparameters, actor_model, critic_model, eval_on_base_policy, trial=None):
    print(f"Training", flush=True)
    action_space_type = 'Box' if type(train_envs[0].action_space) is gym.spaces.Box else 'Discrete'
    if action_space_type == 'Discrete':
        model = PPO(policy_class=ActorFeedForwardDiscreteNN, critic_class=CriticFeedForwardNN,
                    train_envs=train_envs, **hyperparameters)
    else:
        model = PPO(policy_class=ActorFeedForwardContNN, critic_class=CriticFeedForwardNN,
                    train_envs=train_envs, **hyperparameters)
    model.use_base_policy = eval_on_base_policy
    if actor_model != '' and critic_model != '':
        print(f'Loading in {actor_model} and {critic_model}...', flush=True)
        model.actor.load_state_dict(torch.load(actor_model))
        model.critic.load_state_dict(torch.load(critic_model))
        print("Models loaded successfully.", flush=True)
        hyperparameters['finetune'] = True

    elif actor_model != '' or critic_model != '':
        print('Error: either specify both models or none at all!')
        sys.exit(0)

    else:
        print(f'Training from scratch.', flush=True)
    train_time_steps = hyperparameters['train_time_steps']
    if eval_on_base_policy:
        mean_reward, max_reward, irr_results = model.evaluate_on_base_policy(use_test_envs=False)
        print(f'Mean reward: {mean_reward:.2f}\nMax reward: {max_reward:.2f}')
    else:
        mean_reward = model.learn(total_time_steps=train_time_steps, trial=trial)
    return mean_reward


def test(train_envs, hyperparameters, actor_model):
    print(f"Testing", flush=True)
    action_space_type = 'Box' if type(train_envs[0].action_space) is gym.spaces.Box else 'Discrete'
    if action_space_type == 'Discrete':
        model = PPO(policy_class=ActorFeedForwardDiscreteNN, critic_class=CriticFeedForwardNN,
                    train_envs=train_envs, **hyperparameters)
    else:
        model = PPO(policy_class=ActorFeedForwardContNN, critic_class=CriticFeedForwardNN,
                    train_envs=train_envs, **hyperparameters)
    print(f'Testing {actor_model}', flush=True)

    if actor_model == '':
        print("No model file specified. Exiting...", flush=True)
        sys.exit(0)

    model.actor.load_state_dict(torch.load(actor_model))
    model.validate(log_results=True)


def get_ga_policy(policy_path):
    with open(policy_path, 'r') as f:
        ga_results = json.load(f)
    policy = ga_results['best_policy']
    return policy


def main(args):
    hyperparameters = {
        'train_time_steps': args.train_time_steps,
        'train_envs_per_batch': args.train_envs_per_batch,
        'val_envs_n': 5,
        'max_time_steps_per_episode': 200,
        'number_of_training_years': 16,
        'total_years': 21,
        'gamma': args.gamma,
        'update_epochs': args.update_epochs,
        'batch_size': args.batch_size,
        'lr': args.actor_lr,
        'critic_lr': args.critic_lr,
        'clip': args.clip,
        'lamda': args.gae_lambda,
        'ent_coef': args.ent_coef,
        'seed': args.seed,
        'use_richards': args.use_richards,
        'parallel': args.parallel,
        'days_to_irr': args.days_to_irr,
        'finetune': args.finetune,
        'log_results': args.log_results,
        'normalize_rewards': args.normalize_rewards,
        'expert_actions_prob_init': args.expert_actions_prob_init,
        'expert_actions_controller': args.expert_actions_controller,
        'bc_lambda_1': args.bc_lambda_1,
        'bc_lambda_2': args.bc_lambda_2,
        'mode': args.mode,
        'sirp_id': args.sirp_id,
        'treatment_id': args.treatment_id
    }

    use_richards = args.use_richards
    action_set = args.action_set
    assert(action_set in ['depth', 'binary', 'depth_discreet'])

    if use_richards:
        weather_file_path = get_filepath('all_georgia_climate_hourly_rh.txt')
    else:
        weather_file_path = get_filepath('all_georgia_climate_daily.txt')

    weather_df = prepare_weather(weather_file_path, hourly=use_richards)
    eval_year = args.year
    print("Setting up environment configuration...")
    config = south_carolina_cotton_config.copy()
    config['gendf'] = weather_df
    config['use_richards'] = use_richards
    config['action_set'] = action_set
    config['days_to_irr'] = args.days_to_irr
    config['normalize_reward'] = args.normalize_rewards
    config['soil_texture'] = load_field_texture(args.sirp_id, args.treatment_id, use_richards)

    if args.ga_policy_path:
        hyperparameters["ga_policy"] = get_ga_policy(args.ga_policy_path)
        hyperparameters["use_behavior_cloning"] = True

    print("Creating AquaCrop environment...")
    train_envs = []
    for i in range(hyperparameters['train_envs_per_batch']):
        train_envs.append(AquaCropEnv(config))

    # Train or test, depending on the mode specified
    if args.mode == 'train':
        _ = train(train_envs=train_envs, hyperparameters=hyperparameters,
              actor_model=args.actor_model, critic_model=args.critic_model, eval_on_base_policy=args.use_base_policy)
    else:
        test(train_envs=train_envs, hyperparameters=hyperparameters, actor_model=args.actor_model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # mode, actor_model, critic_model, seed
    parser.add_argument("--mode", type=str, required=False, default='train')
    parser.add_argument("--actor_model", type=str, required=False, default='')
    parser.add_argument("--critic_model", type=str, required=False, default='')
    parser.add_argument("--seed", type=int, required=False, default=68)
    parser.add_argument("--use_richards", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--parallel", type=str_to_bool, required=False, metavar='{true/false}', default=True)
    parser.add_argument("--log_results", type=str_to_bool, required=False, metavar='{true/false}', default=True)
    parser.add_argument("--optimize", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--action_set", type=str, required=False, default='depth_discreet')
    parser.add_argument("--n-trials", type=int, required=False, default=200)
    parser.add_argument("--use_base_policy", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--year", type=int, required=False, default=0)
    parser.add_argument("--train_time_steps", type=int, required=False, default=40_000)
    parser.add_argument("--batch_size", type=int, required=False, default=64)
    parser.add_argument("--days_to_irr", type=int, required=False, default=3)
    parser.add_argument("--gamma", type=float, required=False, default=0.999)
    parser.add_argument("--gae_lambda", type=float, required=False, default=1.0)
    parser.add_argument("--finetune", type=str_to_bool, required=False, default=False)
    parser.add_argument("--ga_policy_path", type=str, required=False, default='')
    parser.add_argument("--train_envs_per_batch", type=int, required=False, default=32)
    parser.add_argument("--update_epochs", type=int, required=False, default=10)
    parser.add_argument("--ent_coef", type=float, required=False, default=0.02)
    parser.add_argument("--clip", type=float, required=False, default=0.2)
    parser.add_argument("--actor_lr", type=float, required=False, default=2.5e-4)
    parser.add_argument("--critic_lr", type=float, required=False, default=6.8e-3)
    parser.add_argument("--normalize_rewards", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--expert_actions_controller", type=float, required=False, default=0.997)
    parser.add_argument("--expert_actions_prob_init", type=float, required=False, default=0.9)
    parser.add_argument("--bc_lambda_1", type=float, required=False, default=0.02)
    parser.add_argument("--bc_lambda_2", type=float, required=False, default=0.995)
    parser.add_argument("--sirp_id", type=int, required=False, default=136)
    parser.add_argument("--treatment_id", type=int, required=False, default=6)
    args = parser.parse_args()
    if not args.optimize:
        main(args)
    else:
        args.log_results = False
        optimize(args)