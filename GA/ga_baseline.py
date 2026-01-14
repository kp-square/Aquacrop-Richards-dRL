"""
Genetic Algorithm using CMA-ES (pycma) to maximize average reward for irrigation policy optimization.

This module implements a CMA-ES based optimizer that finds optimal threshold values for
an 8-parameter irrigation policy:
- Parameters 0-3: Soil moisture depletion thresholds for 4 crop growth stages
- Parameters 4-7: Rainfall prediction thresholds for deciding whether to irrigate
"""

import gymnasium as gym
import time
import numpy as np
import random
import cma
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from datetime import datetime, timedelta
import json
import math

ctx = get_context('spawn')


def get_action(policy, obs):
    """
    Determine irrigation action based on policy thresholds and observations.

    Parameters
    ----------
    policy : np.ndarray
        Array of size 8 where:
        - First 4 values: soil moisture depletion thresholds for 4 growth stages
        - Last 4 values: normalized rain thresholds for 4 growth stages
    obs : np.ndarray
        Observations where:
        - obs[0]: soil moisture depletion
        - obs[9:13]: one-hot encoded crop growth stage
        - obs[13:20]: rainfall forecast for next 7 days

    Returns
    -------
    int
        1 to irrigate, 0 to not irrigate
    """
    growth_stage_idx = obs[9:13].tolist().index(1)
    next_week_rain_norm = obs[13:20].sum() / 7
    soil_moisture_depletion = obs[0]

    if soil_moisture_depletion > policy[growth_stage_idx] and next_week_rain_norm < policy[growth_stage_idx + 4]:
        return 1  # Irrigate
    else:
        return 0  # Do not irrigate


def base_policy_action(obs):
    """Base policy for comparison."""
    if obs[0] > 0.4 and obs[1] < 120 and sum([obs[8] + obs[10] + obs[12] + obs[14]]) < 10.0:
        return 1
    return 0


def validate_results(env, policy, num, seed, use_base_policy=False):
    """Run validation episode and return results."""
    if use_base_policy:
        env.normalize_obs = False
    obs, _ = env.reset(options={'idx_year': num}, seed=num + seed)
    rewards = []
    done = False
    irr_results = {}

    while not done:
        if not use_base_policy:
            action = get_action(policy, obs)
        else:
            action = base_policy_action(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        date = datetime(year=env.simcalyear, month=env.month, day=env.day) + timedelta(
            days=env.model._init_cond.dap - 1)
        irr_results[f'{date}'] = env.action_depths[int(action)]
        done = terminated or truncated
        if done:
            break

    return env.simcalyear, sum(rewards), irr_results


def run_episode_and_get_results(env, policy, num, seed):
    """Run a single episode and collect results."""
    obs, _ = env.reset(options={'idx_year': num}, seed=num + seed)
    done = False
    ep_obs = []
    ep_acts = []
    ep_rewards = []
    ep_dones = []

    for ep_t in range(100):
        ep_obs.append(obs)
        action = get_action(policy, obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        ep_dones.append(done)
        ep_rewards.append(reward)
        ep_acts.append(action)
        if done:
            break

    ep_length = ep_t + 1
    return ep_obs, ep_acts, ep_rewards, ep_length, ep_dones


def worker_unpacker(params):
    """Unpack parameters and run episode."""
    seed = params[-1]
    random.seed(seed)
    np.random.seed(seed)
    return run_episode_and_get_results(*params)


def val_worker_unpacker(params):
    """Unpack parameters and run validation."""
    seed = params[-1]
    random.seed(seed)
    np.random.seed(seed)
    return validate_results(*params)


def evaluate_policy_single(args):
    """Evaluate a single policy on one environment/year."""
    env, policy, year_idx, seed = args
    random.seed(seed)
    np.random.seed(seed)

    obs, _ = env.reset(options={'idx_year': year_idx}, seed=year_idx + seed)
    total_reward = 0.0
    done = False

    for _ in range(100):
        action = get_action(policy, obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        done = terminated or truncated
        if done:
            break

    return total_reward


def evaluate_policy_all_years(args):
    """
    Evaluate a single policy across all training years using one environment.
    This function is designed to be called in parallel for different solutions.

    Parameters
    ----------
    args : tuple
        (env, policy, number_of_training_years, seed)

    Returns
    -------
    float
        Negative average reward (for CMA-ES minimization)
    """
    env, policy, number_of_training_years, seed = args
    random.seed(seed)
    np.random.seed(seed)

    policy = np.array(policy)
    # Ensure policy values are bounded
    policy = np.clip(policy, 0.0, 1.0)

    rewards = []

    for year_idx in range(number_of_training_years):
        obs, _ = env.reset(options={'idx_year': year_idx}, seed=year_idx + seed)
        total_reward = 0.0
        done = False

        for _ in range(100):
            action = get_action(policy, obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
            if done:
                break

        rewards.append(total_reward)

    avg_reward = np.mean(rewards)
    # CMA-ES minimizes, so we negate the reward
    return -avg_reward


class GA_CMAES:
    """
    Genetic Algorithm using CMA-ES (Covariance Matrix Adaptation Evolution Strategy)
    to optimize irrigation policy parameters.

    The algorithm optimizes 8 parameters:
    - 4 soil moisture depletion thresholds (one per growth stage)
    - 4 rainfall thresholds (one per growth stage)
    """

    def __init__(self, train_envs, **hyperparameters):
        assert type(train_envs[0].observation_space) is gym.spaces.Box
        assert type(train_envs[0].action_space) in (gym.spaces.Box, gym.spaces.Discrete)

        # Default hyperparameters
        self.parallel = False
        self.use_richards = False
        self.number_of_training_years = 16
        self.val_envs_n = 4
        self.total_years = 20
        self.validate_step = 1
        self.log_results = True
        self.train_envs_per_batch = 16
        self.model_type = 'cmaes'

        # CMA-ES specific parameters
        self.sigma0 = 0.3  # Initial standard deviation
        self.popsize = None  # Population size (None = default)
        self.maxiter = 100  # Maximum iterations

        # Initialize hyperparameters from input
        self._init_hyperparameters(hyperparameters)

        self.val_years = self.total_years - self.number_of_training_years
        self.train_envs = train_envs

        if self.use_richards:
            self.model_type += '_richards'

        self.obs_dim = train_envs[0].observation_space.shape[0]
        if type(train_envs[0].action_space) is gym.spaces.Box:
            self.action_dim = train_envs[0].action_space.shape[0]
        else:
            self.action_dim = train_envs[0].action_space.n

        self.action_space_type = 'Box' if type(train_envs[0].action_space) is gym.spaces.Box else 'Discrete'

        # Initialize policy (8 parameters)
        # First 4: soil moisture thresholds (typically 0-1)
        # Last 4: rain thresholds (typically 0-1)
        self.policy = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])

        self.counter = 0
        self.best_policy = None
        self.best_reward = -np.inf

        self.logger = {
            'delta_t': time.time_ns(),
            'time_steps_so_far': 0,
            'iterations_so_far': 0,
            'batch_length': [],
            'batch_returns': [],
            'actor_losses': [],
            'critic_losses': [],
            'validation_reward': 0.0,
            'best_reward': -np.inf,
            'generation_rewards': [],
        }

    def _init_hyperparameters(self, hyperparameters):
        """Initialize hyperparameters from input dictionary."""
        self.seed = 45
        self.save_freq = 10

        for param, val in hyperparameters.items():
            if param in ['seed', 'number_of_training_years', 'val_envs_n',
                         'total_years', 'train_envs_per_batch', 'maxiter']:
                setattr(self, param, int(val))
            elif param in ['sigma0']:
                setattr(self, param, float(val))
            elif param in ['parallel', 'use_richards', 'log_results']:
                setattr(self, param, bool(val))
            else:
                setattr(self, param, val)

        if self.seed is not None:
            assert type(self.seed) is int
            random.seed(self.seed)
            np.random.seed(self.seed)
            print(f"Successfully set seed to {self.seed}")

    def evaluate_policy(self, policy, env):
        """
        Evaluate a policy across all training years using a single environment.
        This method does NOT use parallelism internally.

        Parameters
        ----------
        policy : np.ndarray
            The 8-parameter policy to evaluate
        env : gym.Env
            The environment to use for evaluation

        Returns
        -------
        float
            Negative average reward (for CMA-ES minimization)
        """
        policy = np.array(policy)

        # Ensure policy values are bounded
        policy = np.clip(policy, 0.0, 1.0)

        rewards = []

        # Evaluate across all training years sequentially
        for year_idx in range(self.number_of_training_years):
            obs, _ = env.reset(options={'idx_year': year_idx}, seed=year_idx + self.counter)
            total_reward = 0.0
            done = False

            for _ in range(100):
                action = get_action(policy, obs)
                obs, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                done = terminated or truncated
                if done:
                    break

            rewards.append(total_reward)

        avg_reward = np.mean(rewards)

        # Track best policy
        if avg_reward > self.best_reward:
            self.best_reward = avg_reward
            self.best_policy = policy.copy()

        # CMA-ES minimizes, so we negate the reward
        return -avg_reward

    def get_action(self, obs):
        """Get action using current policy."""
        return get_action(self.policy, obs)


    def evaluate_on_base_policy(self, use_test_envs):
        """Evaluate using the base policy for comparison."""
        if use_test_envs:
            without_replacement = [self.number_of_training_years + (i % self.val_years)
                                   for i in range(self.val_envs_n)]
        else:
            without_replacement = [i % self.number_of_training_years
                                   for i in range(self.train_envs_per_batch)]

        rewards = []
        all_irr_results = {}

        if self.parallel:
            params = [(self.train_envs[i], self.policy, num, self.seed + i, True)
                      for i, num in enumerate(without_replacement)]
            try:
                with ProcessPoolExecutor(mp_context=ctx) as executor:
                    for simcalyear, reward, irr_results in executor.map(
                            val_worker_unpacker, params):
                        rewards.append(reward)
                        all_irr_results[simcalyear] = irr_results
            except KeyboardInterrupt:
                print("Caught KeyboardInterrupt, shutting down workers...")
                raise
        else:
            for i, num in enumerate(without_replacement):
                simcalyear, reward, irr_results = validate_results(
                    self.train_envs[i], self.policy, num, self.seed + i, True)
                rewards.append(reward)
                all_irr_results[simcalyear] = irr_results

        avg_reward = sum(rewards) / max(1, len(rewards))
        max_reward = max(rewards)
        return avg_reward, max_reward, all_irr_results

    def validate(self, log_results=False, allyears=False):
        """Validate the current policy on validation years."""
        without_replacement = [self.number_of_training_years + (i % self.val_years)
                               for i in range(self.val_envs_n)]
        if allyears:
            without_replacement = list(range(self.number_of_training_years + self.val_years))

        random.seed(self.counter)
        val_rewards = []
        test_results = {}

        if self.parallel:
            params = [(self.train_envs[i], self.policy, num, self.seed + i)
                      for i, num in enumerate(without_replacement)]
            try:
                with ProcessPoolExecutor(mp_context=ctx) as executor:
                    for simcalyear, reward, irr_results in executor.map(
                            val_worker_unpacker, params):
                        val_rewards.append(reward)
                        test_results[simcalyear] = {
                            'irr': irr_results,
                            'reward': reward
                        }
            except KeyboardInterrupt:
                print("Caught KeyboardInterrupt, shutting down workers...")
                raise
        else:
            for i, num in enumerate(without_replacement):
                simcalyear, reward, irr_results = validate_results(
                    self.train_envs[i], self.policy, num, self.seed + i)
                val_rewards.append(reward)
                test_results[simcalyear] = {
                    'irr': irr_results,
                    'reward': reward
                }

        if log_results:
            with open(f'{self.seed}_{self.model_type}_test_results.json', 'w') as f:
                json.dump(test_results, f, indent=2)

        self.logger['validation_reward'] = sum(val_rewards) / max(1, len(val_rewards))

    def learn(self, total_steps):
        """
        Main learning loop using CMA-ES optimization.
        Solutions are evaluated in parallel across multiple environments.

        Parameters
        ----------
        total_steps : int
            Maximum number of generations/iterations

        Returns
        -------
        float
            Best average reward achieved
        """
        print(f"Learning... Running CMA-ES for {total_steps} iterations")
        print(f"Training years: {self.number_of_training_years}")
        print(f"Available environments: {len(self.train_envs)}")
        print(f"Population size: {self.popsize if self.popsize else 'default'}")
        print(f"Initial sigma: {self.sigma0}")
        print(f"Parallel evaluation: {self.parallel}")

        # Initial policy (starting point for optimization)
        x0 = [0.5] * 8  # Start in middle of search space

        # Define bounds for the parameters
        # All parameters are bounded between 0 and 1
        bounds = [[0.0] * 8, [1.0] * 8]

        # CMA-ES options
        opts = {
            'seed': self.seed,
            'maxiter': total_steps,
            'bounds': bounds,
            'verbose': 1 if self.log_results else -9,
            'tolfun': 1e-6,
            'tolx': 1e-6,
        }

        if self.popsize is not None:
            opts['popsize'] = self.popsize

        # Create CMA-ES optimizer
        es = cma.CMAEvolutionStrategy(x0, self.sigma0, opts)

        generation = 0

        while not es.stop():
            # Get candidate solutions
            solutions = es.ask()
            num_solutions = len(solutions)
            env_count = len(self.train_envs)
            iters = math.ceil(num_solutions/env_count)
            # Evaluate solutions in parallel (each solution uses one environment)
            fitness_values = []

            if self.parallel and num_solutions > 1:
                for j in range(iters):
                    # Prepare arguments for parallel evaluation
                    # Each solution gets its own environment from the pool
                    batch_size = min(env_count, num_solutions - (j * env_count))
                    params = [
                        (self.train_envs[i],
                         solutions[j * env_count + i],
                         self.number_of_training_years,
                         self.counter + (batch_size * j) + i)
                        for i in range(batch_size)
                    ]

                    try:
                        with ProcessPoolExecutor(mp_context=ctx, max_workers=min(num_solutions, len(self.train_envs))) as executor:
                            _fitness_values = list(executor.map(evaluate_policy_all_years, params))
                        fitness_values.extend(_fitness_values)
                    except KeyboardInterrupt:
                        print("Caught KeyboardInterrupt, shutting down workers...")
                        raise

                # Update best policy tracking (need to do this after parallel execution)
                for i, (solution, fitness) in enumerate(zip(solutions, fitness_values)):
                    avg_reward = -fitness  # fitness is negated reward
                    if avg_reward > self.best_reward:
                        self.best_reward = avg_reward
                        self.best_policy = np.array(solution).copy()
            else:
                # Sequential evaluation
                fitness_values = []
                for i, solution in enumerate(solutions):
                    env = self.train_envs[i % len(self.train_envs)]
                    fitness = self.evaluate_policy(solution, env)
                    fitness_values.append(fitness)

            self.counter += num_solutions

            # Update CMA-ES with fitness values
            es.tell(solutions, fitness_values)

            # Log progress
            generation += 1
            best_gen_reward = -min(fitness_values)
            avg_gen_reward = -np.mean(fitness_values)

            self.logger['iterations_so_far'] = generation
            self.logger['generation_rewards'].append({
                'generation': generation,
                'best': best_gen_reward,
                'avg': avg_gen_reward,
                'overall_best': self.best_reward
            })

            # Update current policy to best found so far
            self.policy = self.best_policy.copy() if self.best_policy is not None else np.array(solutions[0])

            if self.log_results:
                self._log_summary(generation, best_gen_reward, avg_gen_reward)

            # Periodic validation
            if generation % self.validate_step == 0:
                self.validate(log_results=False)

            es.disp()

        # Final results
        result = es.result
        self.policy = np.array(result.xbest)

        print("\n" + "=" * 60)
        print("CMA-ES Optimization Complete")
        print("=" * 60)
        print(f"Best policy found: {self.policy}")
        print(f"Best average reward: {self.best_reward:.4f}")
        print(f"Total generations: {generation}")
        print(f"Total evaluations: {result.evaluations}")
        print("=" * 60)

        # Final validation with logging
        self.validate(log_results=True)

        # Save best policy
        policy_results = {
            'best_policy': self.policy.tolist(),
            'best_reward': float(self.best_reward),
            'generations': generation,
            'evaluations': result.evaluations,
            'seed': self.seed,
            'sigma0': self.sigma0,
            'training_history': self.logger['generation_rewards']
        }

        with open(f'{self.seed}_{self.model_type}_best_policy.json', 'w') as f:
            json.dump(policy_results, f, indent=2)

        return self.best_reward

    def _log_summary(self, generation, best_reward, avg_reward):
        """Log training progress."""
        delta_t = self.logger['delta_t']
        self.logger['delta_t'] = time.time_ns()
        delta_t = (self.logger['delta_t'] - delta_t) / 1e9

        log_filename = f"{self.seed}_cmaes{'_richards' if self.use_richards else ''}_training_log.txt"

        with open(log_filename, "a") as log_file:
            print(file=log_file)
            print(f"{'=' * 20} Generation #{generation} {'=' * 20}", file=log_file)
            print(f"Time: {delta_t:.2f} secs", file=log_file)
            print(f"Best reward this gen: {best_reward:.4f}", file=log_file)
            print(f"Avg reward this gen: {avg_reward:.4f}", file=log_file)
            print(f"Overall best reward: {self.best_reward:.4f}", file=log_file)
            print(f"Current best policy: {self.best_policy}", file=log_file)
            print(f"Validation reward: {self.logger['validation_reward']:.4f}", file=log_file)
            print("=" * 60, file=log_file)


# Alias for backward compatibility
GA = GA_CMAES


if __name__ == "__main__":
    # Example usage (requires actual environment)
    print("CMA-ES Genetic Algorithm for Irrigation Policy Optimization")
    print("Usage: Create GA_CMAES instance with training environments and call learn()")
    print("\nExample:")
    print("  ga = GA_CMAES(train_envs, seed=42, maxiter=100)")
    print("  best_reward = ga.learn(total_steps=100)")