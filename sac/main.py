from .sac import SAC
from .sac_p import SAC as SAC_P
from .network import GaussianActor, DiscreteActor, SoftQNetwork, DiscreteQNetwork
import torch
import sys
from aquacropGymEnv.aquacrop_env import AquaCropEnv, south_carolina_cotton_config
from aquacrop.aquacrop.utils import prepare_weather, get_filepath
import argparse
import gymnasium as gym
import optuna
import json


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


def objective(trial, args, envs):
    print(f"\n--- Starting Trial {trial.number} ---")
    suggested_hyperparameters = {
        'gamma': trial.suggest_categorical('gamma', [0.90, 0.95, 0.98, 0.99, 0.995, 0.999]),
        'lr': trial.suggest_float('lr', 1e-5, 1e-3, log=True),
        'critic_lr': trial.suggest_float('critic_lr', 1e-5, 1e-2, log=True),
        'tau': trial.suggest_float('tau', 0.001, 0.02, log=True),
        'batch_size': trial.suggest_categorical('batch_size', [64, 128, 256, 512]),
        'buffer_size': trial.suggest_categorical('buffer_size', [50000, 100000, 200000]),
        'learning_starts': trial.suggest_categorical('learning_starts', [500, 1000, 2000]),
        'auto_entropy_tuning': trial.suggest_categorical('auto_entropy_tuning', [True, False]),
    }

    base_hyperparameters = {
        'train_time_steps': args.train_time_steps,
        'train_envs_per_batch': args.train_envs_per_batch,
        'val_envs_n': 6,
        'max_time_steps_per_episode': 200,
        'number_of_training_years': 15,
        'total_years': 21,
        'gamma': args.gamma,
        'batch_size': args.batch_size,
        'lr': args.actor_lr,
        'critic_lr': args.critic_lr,
        'tau': args.tau,
        'seed': args.seed,
        'use_richards': args.use_richards,
        'parallel': args.parallel,
        'days_to_irr': args.days_to_irr,
        'finetune': args.finetune,
        'log_results': args.log_results,
        'n_step_td': args.n_step_td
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


def train(train_envs, test_envs, hyperparameters, actor_model, critic_model, eval_on_base_policy, trial=None):
    print(f"Training SAC", flush=True)
    action_space_type = 'Box' if type(train_envs[0].action_space) is gym.spaces.Box else 'Discrete'

    if hyperparameters['parallel']:
        if action_space_type == 'Discrete':
            model = SAC_P(actor_class=DiscreteActor, critic_class=DiscreteQNetwork,
                        train_envs=train_envs, test_envs=test_envs, **hyperparameters)
        else:
            model = SAC_P(actor_class=GaussianActor, critic_class=SoftQNetwork,
                        train_envs=train_envs, test_envs=test_envs, **hyperparameters)
    else:
        if action_space_type == 'Discrete':
            model = SAC(actor_class=DiscreteActor, critic_class=DiscreteQNetwork,
                        train_envs=train_envs, test_envs=test_envs, **hyperparameters)
        else:
            model = SAC(actor_class=GaussianActor, critic_class=SoftQNetwork,
                        train_envs=train_envs, test_envs=test_envs, **hyperparameters)

    if actor_model != '' and critic_model != '':
        print(f'Loading in {actor_model} and {critic_model}...', flush=True)
        model.actor.load_state_dict(torch.load(actor_model))
        model.critic.load_state_dict(torch.load(critic_model))
        model.critic_target.load_state_dict(model.critic.state_dict())
        print("Models loaded successfully.", flush=True)

    elif actor_model != '' or critic_model != '':
        print('Error: either specify both models or none at all!')
        sys.exit(0)

    else:
        print(f'Training from scratch.', flush=True)

    train_time_steps = hyperparameters['train_time_steps']
    mean_reward = model.learn(total_time_steps=train_time_steps, trial=trial)
    return mean_reward


def test(train_envs, hyperparameters, actor_model):
    print(f"Testing SAC", flush=True)
    action_space_type = 'Box' if type(train_envs[0].action_space) is gym.spaces.Box else 'Discrete'

    if action_space_type == 'Discrete':
        model = SAC(actor_class=DiscreteActor, critic_class=DiscreteQNetwork,
                    train_envs=train_envs, **hyperparameters)
    else:
        model = SAC(actor_class=GaussianActor, critic_class=SoftQNetwork,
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
        'batch_size': args.batch_size,
        'buffer_size': args.buffer_size,
        'learning_starts': args.learning_starts,
        'lr': args.actor_lr,
        'critic_lr': args.critic_lr,
        'tau': args.tau,
        'auto_entropy_tuning': args.auto_entropy_tuning,
        'seed': args.seed,
        'use_richards': args.use_richards,
        'parallel': args.parallel,
        'days_to_irr': args.days_to_irr,
        'finetune': args.finetune,
        'log_results': args.log_results,
        'alpha': args.alpha,
        'n_step_td': args.n_step_td,
        'updates_per_step': args.updates_per_step,
        'expert_actions_prob_init': args.expert_actions_prob_init,
        'expert_actions_controller': args.expert_actions_controller,
        'entropy_weight': args.entropy_weight
    }

    use_richards = args.use_richards
    action_set = args.action_set
    assert action_set in ['depth', 'binary', 'depth_discreet']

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
    config['use_intermediate_reward'] = args.use_intermediate_reward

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

    if args.mode == 'train':
        _ = train(train_envs=train_envs, test_envs=test_envs, hyperparameters=hyperparameters,
                  actor_model=args.actor_model, critic_model=args.critic_model, eval_on_base_policy=args.use_base_policy)
    else:
        test(train_envs=train_envs, hyperparameters=hyperparameters, actor_model=args.actor_model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=False, default='train')
    parser.add_argument("--actor_model", type=str, required=False, default='')
    parser.add_argument("--critic_model", type=str, required=False, default='')
    parser.add_argument("--seed", type=int, required=False, default=69)
    parser.add_argument("--use_richards", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--parallel", type=str_to_bool, required=False, metavar='{true/false}', default=True)
    parser.add_argument("--log_results", type=str_to_bool, required=False, metavar='{true/false}', default=True)
    parser.add_argument("--optimize", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--action_set", type=str, required=False, default='binary')
    parser.add_argument("--n-trials", type=int, required=False, default=200)
    parser.add_argument("--use_base_policy", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--year", type=int, required=False, default=0)
    parser.add_argument("--train_time_steps", type=int, required=False, default=20_000)
    parser.add_argument("--batch_size", type=int, required=False, default=256)
    parser.add_argument("--buffer_size", type=int, required=False, default=100000)
    parser.add_argument("--learning_starts", type=int, required=False, default=1000)
    parser.add_argument("--days_to_irr", type=int, required=False, default=3)
    parser.add_argument("--gamma", type=float, required=False, default=0.9995)
    parser.add_argument("--tau", type=float, required=False, default=0.005)
    parser.add_argument("--finetune", type=str_to_bool, required=False, default=False)
    parser.add_argument("--train_envs_per_batch", type=int, required=False, default=16)
    parser.add_argument("--auto_entropy_tuning", type=str_to_bool, required=False, default=True)
    parser.add_argument("--actor_lr", type=float, required=False, default=3e-4)
    parser.add_argument("--critic_lr", type=float, required=False, default=3e-4)
    parser.add_argument("--alpha", type=float, required=False, default=0.2)
    parser.add_argument("--normalize_reward", type=str_to_bool, required=False, metavar='{true/false}', default=True)
    parser.add_argument("--use_intermediate_reward", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--n_step_td", type=int, required=False, default=60)
    parser.add_argument("--updates_per_step", type=int, required=False, default=2)
    parser.add_argument("--ga_policy_path", type=str, required=False, default='')
    parser.add_argument("--expert_actions_controller", type=float, required=False, default=0.9999)
    parser.add_argument("--expert_actions_prob_init", type=float, required=False, default=0.5)
    parser.add_argument("--entropy_weight", type=float, required=False, default=0.3)
    args = parser.parse_args()

    if not args.optimize:
        main(args)
    else:
        args.log_results = False
        optimize(args)
