import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from .aquacrop_env import AquaCropEnv, south_carolina_cotton_config
from aquacrop.aquacrop.utils import prepare_weather, get_filepath
import time

# Import the environment (assuming the code is saved as aquacrop_env.py)
# from aquacrop_env import AquaCropEnv, south_carolina_cotton_config

def generate_mock_weather_data(years=70, start_year=1995):
    """Generate mock weather data for testing"""
    data = []

    for year in range(1, years + 1):
        # Create dates for a full year
        start_date = datetime(start_year, 1, 1)
        for day in range(365):
            current_date = start_date + timedelta(days=day)

            # Mock weather data with seasonal patterns
            day_of_year = day + 1
            temp_base = 15 + 10 * np.sin(2 * np.pi * day_of_year / 365)

            data.append({
                'Date': current_date,
                'MinTemp': temp_base - 5 + np.random.normal(0, 2),
                'MaxTemp': temp_base + 10 + np.random.normal(0, 3),
                'Precipitation': max(0, np.random.exponential(2)),
                'ReferenceET': max(0.1, 4 + 2 * np.sin(2 * np.pi * day_of_year / 365) + np.random.normal(0, 0.5)),
                'simyear': year
            })

    return pd.DataFrame(data)


def test_aquacrop_environment():
    """Test the AquaCrop environment with basic functionality"""
    use_richards = False
    print("Generating mock weather data...")
    if use_richards:
        weather_file_path = get_filepath('all_georgia_climate_hourly_rh.txt')
    else:
        weather_file_path = get_filepath('all_georgia_climate_daily.txt')
    weather_df = prepare_weather(weather_file_path, hourly=use_richards)
    #weather_df = generate_mock_weather_data()

    print("Setting up environment configuration...")
    config = south_carolina_cotton_config.copy()
    config['gendf'] = weather_df
    config['use_richards'] = use_richards

    print("Creating AquaCrop environment...")
    env = AquaCropEnv(config)

    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")

    print("\nRunning test episode...")

    # Reset environment
    obs, info = env.reset()
    print(f"Initial observation shape: {obs.shape}")
    print(f"Initial observation: {obs}")

    total_reward = 0
    steps = 0
    max_steps = 50  # Limit steps to avoid long runs
    start_time = time.time()
    while steps < max_steps:
        # Sample random action
        if env.action_set == 'smt4':
            action = env.action_space.sample()  # Random action in [-1, 1] for each element
        elif env.action_set == 'depth_discreet':
            action = env.action_space.sample()  # Random discrete action
        elif env.action_set == 'binary':
            action = env.action_space.sample()  # Random binary action
        else:
            action = env.action_space.sample()

        print(f"Step {steps + 1}, Action: {action}")

        # Take step
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1

        print(f"  Reward: {reward:.4f}, Total reward: {total_reward:.4f}")
        print(f"  Terminated: {terminated}")

        if terminated:
            print("Episode finished!")
            break
    total_time = time.time() - start_time
    print(f"Total time taken: {total_time} secs.")
    print(f"\nEpisode completed in {steps} steps")
    print(f"Total reward: {total_reward:.4f}")

    # Test observation normalization
    print("\nTesting observation normalization...")
    env.get_mean_std(num_reps=2)  # Small number for quick test
    print(f"Observation mean shape: {env.mean.shape}")
    print(f"Observation std shape: {env.std.shape}")

    print("\nEnvironment test completed successfully!")


if __name__ == "__main__":
    test_aquacrop_environment()