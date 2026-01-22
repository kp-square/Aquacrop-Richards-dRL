from .ga_de import GA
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


def train(train_envs, hyperparameters, eval_on_base_policy):
    print(f"Training", flush=True)
    action_space_type = 'Box' if type(train_envs[0].action_space) is gym.spaces.Box else 'Discrete'
    if action_space_type == 'Discrete':
        model = GA(train_envs=train_envs, **hyperparameters)
    else:
        model = GA(train_envs=train_envs, **hyperparameters)

    model.use_base_policy = eval_on_base_policy

    train_time_steps = hyperparameters['train_time_steps']
    if eval_on_base_policy:
        mean_reward, max_reward, irr_results = model.evaluate_on_base_policy(use_test_envs=False)
        print(f'Mean reward: {mean_reward:.2f}\nMax reward: {max_reward:.2f}')
    else:
        mean_reward = model.learn(train_time_steps)
    return mean_reward


def test(train_envs, hyperparameters, actor_model):
    print(f"Testing", flush=True)
    action_space_type = 'Box' if type(train_envs[0].action_space) is gym.spaces.Box else 'Discrete'
    if action_space_type == 'Discrete':
        model = GA(train_envs=train_envs, **hyperparameters)
    else:
        model = GA(train_envs=train_envs, **hyperparameters)
    print(f'Testing {actor_model}', flush=True)

    if actor_model == '':
        print("No model file specified. Exiting...", flush=True)
        sys.exit(0)

    model.validate(log_results=True)


def main(args):
    hyperparameters = {
        'train_time_steps': args.train_time_steps,
        'train_envs_per_batch': args.envs_per_batch,
        'val_envs_n': 5,
        'max_time_steps_per_episode': 100,
        'number_of_training_years': 16,
        'total_years': 21,
        'gamma': 0.99,
        'n_updates_per_iteration': 15,
        'batch_size': 64,
        'lr': 1.0e-04,
        'clip': 0.2,
        'lamda': 0.98,
        'ent_coef': 0.05,
        'seed': args.seed,
        'use_richards': args.use_richards,
        'parallel': args.parallel,
        'days_to_irr': args.days_to_irr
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

    print("Creating AquaCrop environment...")
    train_envs = []
    for i in range(hyperparameters['train_envs_per_batch']):
        train_envs.append(AquaCropEnv(config))

    # Train or test, depending on the mode specified
    if args.mode == 'train':
        _ = train(train_envs=train_envs, hyperparameters=hyperparameters, eval_on_base_policy=args.use_base_policy)
    else:
        test(train_envs=train_envs, hyperparameters=hyperparameters, actor_model=args.actor_model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # mode, actor_model, critic_model, seed
    parser.add_argument("--mode", type=str, required=False, default='train')
    parser.add_argument("--actor_model", type=str, required=False, default='')
    parser.add_argument("--critic_model", type=str, required=False, default='')
    parser.add_argument("--seed", type=int, required=False, default=82)
    parser.add_argument("--use_richards", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--parallel", type=str_to_bool, required=False, metavar='{true/false}', default=True)
    parser.add_argument("--log_results", type=str_to_bool, required=False, metavar='{true/false}', default=True)
    parser.add_argument("--optimize", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--action_set", type=str, required=False, default='binary')
    parser.add_argument("--n-trials", type=int, required=False, default=200)
    parser.add_argument("--use_base_policy", type=str_to_bool, required=False, metavar='{true/false}', default=False)
    parser.add_argument("--year", type=int, required=False, default=0)
    parser.add_argument("--days_to_irr", type=int, required=False, default=7)
    parser.add_argument("--train_time_steps", type=int, required=False, default=1000)
    parser.add_argument("--envs_per_batch", type=int, required=False, default=32)
    args = parser.parse_args()
    if not args.optimize:
        main(args)
    else:
        args.log_results = False
