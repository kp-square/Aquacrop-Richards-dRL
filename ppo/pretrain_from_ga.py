"""
Pre-train PPO actor/critic using data generated from GA policy.
This implements behavioral cloning (imitation learning) to initialize PPO
with knowledge from the GA-optimized threshold policy.

Usage:
    python -m ppo.pretrain_from_ga --ga_policy_path ./83_de_best_policy.json --seed 75 --days_to_irr 7
"""

import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
import random

from aquacropGymEnv.aquacrop_env import AquaCropEnv, south_carolina_cotton_config
from aquacrop.aquacrop.utils import prepare_weather, get_filepath
from .network import ActorFeedForwardDiscreteNN, CriticFeedForwardNN


def str_to_bool(value: str) -> bool:
    if isinstance(value, bool):
        return value
    if value.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif value.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError(f"'{value}' is not a valid boolean value.")


def get_ga_action(policy, obs):
    """Get action from GA threshold policy."""
    growth_stage_idx = obs[9:13].tolist().index(1)
    next_week_rain_norm = obs[13:20].sum() / 7
    soil_moisture_depletion = obs[0]

    if soil_moisture_depletion > policy[growth_stage_idx] and next_week_rain_norm < policy[growth_stage_idx + 4]:
        return 1  # Irrigate
    else:
        return 0  # Do not irrigate


def collect_ga_data(envs, policy, num_episodes_per_env, seed):
    """Collect observation-action pairs using GA policy."""
    observations = []
    actions = []
    rewards = []

    print(f"Collecting data from {len(envs)} environments, {num_episodes_per_env} episodes each...")

    for env_idx, env in enumerate(envs):
        for ep in range(num_episodes_per_env):
            obs, _ = env.reset(options={'idx_year': env_idx % 16}, seed=seed + env_idx + ep)
            done = False
            ep_reward = 0

            while not done:
                action = get_ga_action(policy, obs)
                observations.append(obs.copy())
                actions.append(action)

                obs, reward, terminated, truncated, _ = env.step(action)
                ep_reward += reward
                done = terminated or truncated

            rewards.append(ep_reward)

        if (env_idx + 1) % 5 == 0:
            print(f"  Collected from {env_idx + 1}/{len(envs)} environments")

    print(f"Collected {len(observations)} observation-action pairs")
    print(f"Average episode reward: {np.mean(rewards):.2f}")

    return np.array(observations, dtype=np.float32), np.array(actions, dtype=np.int64), rewards


def pretrain_actor(actor, observations, actions, epochs=100, batch_size=64, lr=1e-3):
    """Pre-train actor using behavioral cloning (cross-entropy loss for discrete actions)."""
    print(f"\nPre-training actor for {epochs} epochs...")

    obs_tensor = torch.from_numpy(observations)
    act_tensor = torch.from_numpy(actions)

    dataset = TensorDataset(obs_tensor, act_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = Adam(actor.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        epoch_loss = 0
        correct = 0
        total = 0

        for batch_obs, batch_acts in dataloader:
            optimizer.zero_grad()

            logits = actor(batch_obs)
            loss = criterion(logits, batch_acts)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            _, predicted = torch.max(logits.data, 1)
            total += batch_acts.size(0)
            correct += (predicted == batch_acts).sum().item()

        accuracy = 100 * correct / total

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}/{epochs}: Loss = {epoch_loss/len(dataloader):.4f}, Accuracy = {accuracy:.2f}%")

    print(f"Final accuracy: {accuracy:.2f}%")
    return actor


def pretrain_critic(critic, envs, policy, num_episodes, gamma=0.99, epochs=50, batch_size=64, lr=1e-3, seed=0):
    """Pre-train critic using Monte Carlo returns from GA policy rollouts."""
    print(f"\nPre-training critic for {epochs} epochs...")

    observations = []
    returns = []

    for env_idx, env in enumerate(envs[:min(len(envs), num_episodes)]):
        obs, _ = env.reset(options={'idx_year': env_idx % 16}, seed=seed + env_idx)
        done = False
        ep_obs = []
        ep_rewards = []

        while not done:
            action = get_ga_action(policy, obs)
            ep_obs.append(obs.copy())

            obs, reward, terminated, truncated, _ = env.step(action)
            ep_rewards.append(reward)
            done = terminated or truncated

        # Compute discounted returns
        ep_returns = []
        G = 0
        for r in reversed(ep_rewards):
            G = r + gamma * G
            ep_returns.insert(0, G)

        observations.extend(ep_obs)
        returns.extend(ep_returns)

    obs_tensor = torch.from_numpy(np.array(observations, dtype=np.float32))
    ret_tensor = torch.tensor(returns, dtype=torch.float32)

    dataset = TensorDataset(obs_tensor, ret_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = Adam(critic.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        epoch_loss = 0

        for batch_obs, batch_returns in dataloader:
            optimizer.zero_grad()

            values = critic(batch_obs).squeeze()
            loss = criterion(values, batch_returns)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}/{epochs}: Loss = {epoch_loss/len(dataloader):.4f}")

    return critic


def main(args):
    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load GA policy
    print(f"Loading GA policy from {args.ga_policy_path}")
    with open(args.ga_policy_path, 'r') as f:
        ga_results = json.load(f)
    policy = np.array(ga_results['best_policy'])
    print(f"GA policy: {policy}")
    print(f"GA best reward: {ga_results['best_reward']:.2f}")

    # Setup environment
    use_richards = args.use_richards
    if use_richards:
        weather_file_path = get_filepath('all_georgia_climate_hourly_rh.txt')
    else:
        weather_file_path = get_filepath('all_georgia_climate_daily.txt')

    weather_df = prepare_weather(weather_file_path, hourly=use_richards)

    config = south_carolina_cotton_config.copy()
    config['gendf'] = weather_df
    config['use_richards'] = use_richards
    config['action_set'] = 'binary'
    config['days_to_irr'] = args.days_to_irr

    print(f"\nCreating {args.num_envs} environments...")
    envs = []
    for i in range(args.num_envs):
        envs.append(AquaCropEnv(config))

    # Get dimensions
    obs_dim = envs[0].observation_space.shape[0]
    action_dim = envs[0].action_space.n

    print(f"Observation dim: {obs_dim}, Action dim: {action_dim}")

    # Create networks
    actor = ActorFeedForwardDiscreteNN(obs_dim, action_dim)
    critic = CriticFeedForwardNN(obs_dim, 1)

    # Collect data using GA policy
    observations, actions, rewards = collect_ga_data(
        envs, policy,
        num_episodes_per_env=args.episodes_per_env,
        seed=args.seed
    )

    # Pre-train actor with behavioral cloning
    actor = pretrain_actor(
        actor, observations, actions,
        epochs=args.actor_epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )

    # Pre-train critic with Monte Carlo returns
    critic = pretrain_critic(
        critic, envs, policy,
        num_episodes=args.num_envs,
        gamma=args.gamma,
        epochs=args.critic_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed
    )

    # Save pre-trained models
    actor_path = f'./{args.seed}_d{args.days_to_irr}_ga_pretrain_actor.pth'
    critic_path = f'./{args.seed}_d{args.days_to_irr}_ga_pretrain_critic.pth'

    torch.save(actor.state_dict(), actor_path)
    torch.save(critic.state_dict(), critic_path)

    print(f"\nSaved pre-trained models:")
    print(f"  Actor: {actor_path}")
    print(f"  Critic: {critic_path}")
    print("\nUse these models with PPO fine-tuning:")
    print(f"  python -m ppo.main --actor_model {actor_path} --critic_model {critic_path} --days_to_irr {args.days_to_irr} ...")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pre-train PPO from GA policy')
    parser.add_argument("--ga_policy_path", type=str, required=True, help="Path to GA best policy JSON")
    parser.add_argument("--seed", type=int, default=75)
    parser.add_argument("--use_richards", type=str_to_bool, default=False)
    parser.add_argument("--days_to_irr", type=int, default=7)
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--episodes_per_env", type=int, default=3)
    parser.add_argument("--actor_epochs", type=int, default=100)
    parser.add_argument("--critic_epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    args = parser.parse_args()
    main(args)
