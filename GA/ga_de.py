"""
Genetic Algorithm using Differential Evolution (DE) to maximize average reward
for irrigation policy optimization.

This module implements a DE-based optimizer that finds optimal threshold values for
an 8-parameter irrigation policy:
- Parameters 0-3: Soil moisture depletion thresholds for 4 crop growth stages
- Parameters 4-7: Rainfall prediction thresholds for deciding whether to irrigate
"""

import gymnasium as gym
import time
import numpy as np
import random
from scipy.optimize import differential_evolution
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from datetime import datetime, timedelta
import json, math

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
        Negative average reward (for DE minimization)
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
    # DE minimizes, so we negate the reward
    return -avg_reward


class GA_DE:
    """
    Genetic Algorithm using Differential Evolution (DE) to optimize
    irrigation policy parameters.

    The algorithm optimizes 8 parameters:
    - 4 soil moisture depletion thresholds (one per growth stage)
    - 4 rainfall thresholds (one per growth stage)

    DE Parameters:
    - strategy: The DE strategy to use (default: 'best1bin')
    - mutation: Mutation factor F in [0, 2] (default: 0.8)
    - recombination: Crossover probability CR in [0, 1] (default: 0.7)
    - popsize: Population size multiplier (default: 15, actual = 15 * 8 = 120)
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
        self.model_type = 'de'

        # Differential Evolution specific parameters
        self.strategy = 'best1bin'  # DE strategy
        self.mutation = (0.5, 1.0)  # Mutation factor F (dithering range)
        self.recombination = 0.7  # Crossover probability CR
        self.popsize = 2  # Population size multiplier
        self.maxiter = 5  # Maximum iterations
        self.tol = 1e-6  # Tolerance for convergence
        self.atol = 1e-6  # Absolute tolerance
        self.polish = False  # Whether to polish with L-BFGS-B
        self.init = 'latinhypercube'  # Population initialization method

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
        self.policy = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])

        self.counter = 0
        self.best_policy = None
        self.best_reward = -np.inf
        self.generation = 0

        # For parallel evaluation
        self._current_population = None
        self._fitness_cache = {}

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
        self.days_to_irr = 7  # default irrigation interval

        for param, val in hyperparameters.items():
            if param in ['seed', 'number_of_training_years', 'val_envs_n',
                         'total_years', 'train_envs_per_batch', 'maxiter', 'popsize']:
                setattr(self, param, int(val))
            elif param in ['recombination', 'tol', 'atol']:
                setattr(self, param, float(val))
            elif param in ['mutation']:
                # mutation can be a tuple or single value
                if isinstance(val, (list, tuple)):
                    setattr(self, param, tuple(val))
                else:
                    setattr(self, param, float(val))
            elif param in ['parallel', 'use_richards', 'log_results', 'polish']:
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
            Negative average reward (for DE minimization)
        """
        policy = np.array(policy)
        policy = np.clip(policy, 0.0, 1.0)

        rewards = []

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

        return -avg_reward

    def _objective_function_sequential(self, policy):
        """
        Objective function for DE (sequential version).
        Evaluates a single policy using the first available environment.
        """
        self.counter += 1
        env = self.train_envs[0]
        fitness = self.evaluate_policy(policy, env)
        return fitness

    def _objective_function_vectorized(self, policies):
        """
        Objective function for DE (parallel version).
        Evaluates a single policy using the first available environment.
        """
        self.counter += 1

        if len(policies.shape) != 2:
            print('stop')
        num_solutions = policies.shape[1]
        env_count = len(self.train_envs)
        iters = math.ceil(num_solutions / env_count)
        # Evaluate solutions in parallel (each solution uses one environment)
        fitness_values = []

        if num_solutions > 1:
            for j in range(iters):
                # Prepare arguments for parallel evaluation
                # Each solution gets its own environment from the pool
                batch_size = min(env_count, num_solutions - (j * env_count))
                params = [
                    (self.train_envs[i],
                     policies[:, j * env_count + i].flatten(),
                     self.number_of_training_years,
                     self.counter + (batch_size * j) + i)
                    for i in range(batch_size)
                ]

                try:
                    if self.parallel:
                        with ProcessPoolExecutor(mp_context=ctx,
                                                 max_workers=min(num_solutions, len(self.train_envs))) as executor:
                            _fitness_values = list(executor.map(evaluate_policy_all_years, params))
                    else:
                        _fitness_values = [evaluate_policy_all_years(p) for p in params]
                    fitness_values.extend(_fitness_values)
                except KeyboardInterrupt:
                    print("Caught KeyboardInterrupt, shutting down workers...")
                    raise

        return fitness_values

    def _evaluate_population_parallel(self, population):
        """
        Evaluate entire population in parallel.

        Parameters
        ----------
        population : list of np.ndarray
            List of candidate solutions

        Returns
        -------
        list of float
            Fitness values for each solution
        """
        num_solutions = len(population)

        params = [
            (self.train_envs[i % len(self.train_envs)],
             population[i],
             self.number_of_training_years,
             self.counter + i)
            for i in range(num_solutions)
        ]

        try:
            with ProcessPoolExecutor(
                    mp_context=ctx,
                    max_workers=min(num_solutions, len(self.train_envs))
            ) as executor:
                fitness_values = list(executor.map(evaluate_policy_all_years, params))
        except KeyboardInterrupt:
            print("Caught KeyboardInterrupt, shutting down workers...")
            raise

        # Update best policy tracking
        for i, (solution, fitness) in enumerate(zip(population, fitness_values)):
            avg_reward = -fitness
            if avg_reward > self.best_reward:
                self.best_reward = avg_reward
                self.best_policy = np.array(solution).copy()

        self.counter += num_solutions
        return fitness_values

    def get_action(self, obs):
        """Get action using current policy."""
        return get_action(self.policy, obs)

    def rollout(self):
        """
        Collect episode rollouts using current policy.
        """
        batch_obs = []
        batch_acts = []
        batch_rewards = []
        batch_lengths = []
        batch_done = []

        without_replacement = [i % self.number_of_training_years
                               for i in range(self.train_envs_per_batch)]
        random.seed(self.counter)
        random.shuffle(without_replacement)

        if self.parallel:
            params = [(self.train_envs[i], self.policy, num, self.counter)
                      for i, num in enumerate(without_replacement)]
            try:
                with ProcessPoolExecutor(mp_context=ctx) as executor:
                    for ep_obs, ep_acts, ep_rewards, ep_length, ep_dones in executor.map(
                            worker_unpacker, params):
                        batch_obs.extend(ep_obs)
                        batch_acts.extend(ep_acts)
                        batch_rewards.append(ep_rewards)
                        batch_lengths.append(ep_length)
                        batch_done.append(ep_dones)
            except KeyboardInterrupt:
                print("Caught KeyboardInterrupt, shutting down workers...")
                raise
        else:
            for i, num in enumerate(without_replacement):
                ep_obs, ep_acts, ep_rewards, ep_length, ep_dones = \
                    run_episode_and_get_results(self.train_envs[i], self.policy, num, self.counter)
                batch_obs.extend(ep_obs)
                batch_acts.extend(ep_acts)
                batch_rewards.append(ep_rewards)
                batch_lengths.append(ep_length)
                batch_done.append(ep_dones)

        batch_obs = np.array(batch_obs, dtype=np.float32)
        batch_acts = np.array(batch_acts, dtype=np.float32)

        self.logger['batch_rewards'] = batch_rewards
        self.logger['batch_lengths'] = batch_lengths

        return batch_obs, batch_acts, batch_rewards, batch_lengths, batch_done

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
            with open(f'{self.seed}_d{self.days_to_irr}_{self.model_type}_test_results.json', 'w') as f:
                json.dump(test_results, f, indent=2)

        self.logger['validation_reward'] = sum(val_rewards) / max(1, len(val_rewards))

    def _callback(self, xk, convergence):
        """
        Callback function called after each generation of DE.

        Parameters
        ----------
        xk : np.ndarray
            Current best solution
        convergence : float
            Fractional value of convergence

        Returns
        -------
        bool
            True to stop optimization, False to continue
        """
        self.generation += 1
        #current_reward = -self._objective_function_sequential(xk)

        self.logger['iterations_so_far'] = self.generation
        self.logger['generation_rewards'].append({
            'generation': self.generation,
            'best': self.best_reward,
            #'current': current_reward,
            'convergence': convergence
        })

        # Update current policy
        self.policy = self.best_policy.copy() if self.best_policy is not None else xk.copy()

        if self.log_results:
            self._log_summary(self.generation, self.best_reward, convergence)

        # Periodic validation
        # if self.generation % self.validate_step == 0:
        #     self.validate(log_results=False)

        return False  # Continue optimization

    def learn(self, total_steps):
        """
        Main learning loop using Differential Evolution optimization.

        Parameters
        ----------
        total_steps : int
            Maximum number of generations/iterations

        Returns
        -------
        float
            Best average reward achieved
        """
        print(f"Learning... Running Differential Evolution for {total_steps} iterations")
        print(f"Training years: {self.number_of_training_years}")
        print(f"Available environments: {len(self.train_envs)}")
        print(f"Population size: {self.popsize} (actual: {self.popsize * 8})")
        print(f"Strategy: {self.strategy}")
        print(f"Mutation: {self.mutation}")
        print(f"Recombination: {self.recombination}")
        print(f"Parallel evaluation: {self.parallel}")

        # Define bounds for the 8 parameters (all between 0 and 1)
        bounds = [(0.0, 1.0)] * 8

        self.maxiter = total_steps
        self.generation = 0

        # Sequential evaluation
        result = differential_evolution(
            func=self._objective_function_vectorized,
            bounds=bounds,
            strategy=self.strategy,
            maxiter=self.maxiter,
            popsize=self.popsize,
            tol=self.tol,
            atol=self.atol,
            mutation=self.mutation,
            recombination=self.recombination,
            seed=self.seed,
            callback=self._callback,
            polish=self.polish,
            init=self.init,
            workers=1,
            updating='immediate',
            vectorized=True
        )

        # Final results
        self.policy = np.array(result.x)
        final_reward = -result.fun

        # Update best if final is better
        if final_reward > self.best_reward:
            self.best_reward = final_reward
            self.best_policy = self.policy.copy()

        print("\n" + "=" * 60)
        print("Differential Evolution Optimization Complete")
        print("=" * 60)
        print(f"Best policy found: {self.best_policy}")
        print(f"Best average reward: {self.best_reward:.4f}")
        print(f"Final policy reward: {final_reward:.4f}")
        print(f"Total generations: {self.generation}")
        print(f"Total function evaluations: {result.nfev}")
        print(f"Success: {result.success}")
        print(f"Message: {result.message}")
        print("=" * 60)

        # Use best policy for final validation
        self.policy = self.best_policy.copy()

        # Final validation with logging
        self.validate(log_results=True)

        # Save best policy
        policy_results = {
            'best_policy': self.best_policy.tolist(),
            'best_reward': float(self.best_reward),
            'final_reward': float(final_reward),
            'generations': self.generation,
            'function_evaluations': result.nfev,
            'success': result.success,
            'message': result.message,
            'seed': self.seed,
            'strategy': self.strategy,
            'mutation': self.mutation if isinstance(self.mutation, float) else list(self.mutation),
            'recombination': self.recombination,
            'popsize': self.popsize,
            'training_history': self.logger['generation_rewards']
        }

        with open(f'{self.seed}_d{self.days_to_irr}_{self.model_type}_best_policy.json', 'w') as f:
            json.dump(policy_results, f, indent=2)

        return self.best_reward

    def learn_custom_parallel(self, total_steps):
        """
        Alternative learning loop with custom parallel population evaluation.
        This method gives more control over parallel evaluation of the population.

        Parameters
        ----------
        total_steps : int
            Maximum number of generations/iterations

        Returns
        -------
        float
            Best average reward achieved
        """
        print(f"Learning... Running DE with custom parallel evaluation for {total_steps} iterations")
        print(f"Training years: {self.number_of_training_years}")
        print(f"Available environments: {len(self.train_envs)}")
        print(f"Population size: {self.popsize * 8}")
        print(f"Strategy: {self.strategy}")

        # Initialize population
        n_params = 8
        pop_size = self.popsize * n_params

        # Initialize population using Latin Hypercube Sampling
        from scipy.stats import qmc
        sampler = qmc.LatinHypercube(d=n_params, seed=self.seed)
        population = sampler.random(n=pop_size)  # Values in [0, 1]

        # Evaluate initial population in parallel
        print("Evaluating initial population...")
        fitness = self._evaluate_population_parallel(list(population))
        fitness = np.array(fitness)

        # DE parameters
        F = self.mutation if isinstance(self.mutation, float) else np.mean(self.mutation)
        CR = self.recombination

        best_idx = np.argmin(fitness)
        best_solution = population[best_idx].copy()
        best_fitness = fitness[best_idx]

        self.generation = 0

        for gen in range(total_steps):
            self.generation = gen + 1

            # Generate trial vectors
            trial_population = []

            for i in range(pop_size):
                # Select three random distinct indices different from i
                idxs = [idx for idx in range(pop_size) if idx != i]
                a, b, c = np.random.choice(idxs, 3, replace=False)

                # Mutation (DE/rand/1)
                if self.strategy == 'best1bin':
                    mutant = best_solution + F * (population[a] - population[b])
                elif self.strategy == 'rand1bin':
                    mutant = population[a] + F * (population[b] - population[c])
                elif self.strategy == 'currenttobest1bin':
                    mutant = population[i] + F * (best_solution - population[i]) + F * (population[a] - population[b])
                else:
                    # Default to rand1bin
                    mutant = population[a] + F * (population[b] - population[c])

                # Clip to bounds
                mutant = np.clip(mutant, 0.0, 1.0)

                # Crossover (binomial)
                cross_points = np.random.rand(n_params) < CR
                if not np.any(cross_points):
                    cross_points[np.random.randint(0, n_params)] = True

                trial = np.where(cross_points, mutant, population[i])
                trial_population.append(trial)

            # Evaluate trial population in parallel
            trial_fitness = self._evaluate_population_parallel(trial_population)
            trial_fitness = np.array(trial_fitness)

            # Selection
            for i in range(pop_size):
                if trial_fitness[i] < fitness[i]:
                    population[i] = trial_population[i]
                    fitness[i] = trial_fitness[i]

                    if fitness[i] < best_fitness:
                        best_fitness = fitness[i]
                        best_solution = population[i].copy()

            # Logging
            best_reward = -best_fitness
            avg_fitness = -np.mean(fitness)

            self.logger['iterations_so_far'] = self.generation
            self.logger['generation_rewards'].append({
                'generation': self.generation,
                'best': best_reward,
                'avg': avg_fitness,
                'overall_best': self.best_reward
            })

            self.policy = self.best_policy.copy() if self.best_policy is not None else best_solution.copy()

            if self.log_results:
                self._log_summary(self.generation, best_reward, avg_fitness)

            if self.generation % self.validate_step == 0:
                self.validate(log_results=False)

            print(f"Generation {self.generation}: Best={best_reward:.4f}, Avg={avg_fitness:.4f}")

            # Check convergence
            if np.std(fitness) < self.tol:
                print(f"Converged at generation {self.generation}")
                break

        # Final results
        self.policy = best_solution

        print("\n" + "=" * 60)
        print("Differential Evolution (Custom Parallel) Complete")
        print("=" * 60)
        print(f"Best policy found: {self.best_policy}")
        print(f"Best average reward: {self.best_reward:.4f}")
        print(f"Total generations: {self.generation}")
        print("=" * 60)

        self.policy = self.best_policy.copy()
        self.validate(log_results=True)

        policy_results = {
            'best_policy': self.best_policy.tolist(),
            'best_reward': float(self.best_reward),
            'generations': self.generation,
            'seed': self.seed,
            'strategy': self.strategy,
            'mutation': F,
            'recombination': self.recombination,
            'popsize': self.popsize,
            'training_history': self.logger['generation_rewards']
        }

        with open(f'{self.seed}_d{self.days_to_irr}_{self.model_type}_best_policy.json', 'w') as f:
            json.dump(policy_results, f, indent=2)

        return self.best_reward

    def _log_summary(self, generation, best_reward, avg_or_convergence):
        """Log training progress."""
        delta_t = self.logger['delta_t']
        self.logger['delta_t'] = time.time_ns()
        delta_t = (self.logger['delta_t'] - delta_t) / 1e9

        log_filename = f"{self.seed}_d{self.days_to_irr}_de{'_richards' if self.use_richards else ''}_training_log.txt"

        with open(log_filename, "a") as log_file:
            print(file=log_file)
            print(f"{'=' * 20} Generation #{generation} {'=' * 20}", file=log_file)
            print(f"Time: {delta_t:.2f} secs", file=log_file)
            print(f"Best reward: {best_reward:.4f}", file=log_file)
            print(f"Avg/Convergence: {avg_or_convergence:.6f}", file=log_file)
            print(f"Overall best reward: {self.best_reward:.4f}", file=log_file)
            if self.best_policy is not None:
                print(f"Current best policy: {self.best_policy}", file=log_file)
            print(f"Validation reward: {self.logger['validation_reward']:.4f}", file=log_file)
            print("=" * 60, file=log_file)


# Alias for backward compatibility
GA = GA_DE

if __name__ == "__main__":
    print("Differential Evolution (DE) for Irrigation Policy Optimization")
    print("=" * 60)
    print("\nAvailable DE strategies:")
    print("  - 'best1bin': DE/best/1/bin (default)")
    print("  - 'rand1bin': DE/rand/1/bin")
    print("  - 'currenttobest1bin': DE/current-to-best/1/bin")
    print("  - 'best2bin': DE/best/2/bin")
    print("  - 'rand2bin': DE/rand/2/bin")
    print("\nUsage:")
    print("  ga = GA_DE(train_envs, seed=42, maxiter=100, parallel=True)")
    print("  best_reward = ga.learn(total_steps=100)")
    print("\nFor custom parallel evaluation:")
    print("  best_reward = ga.learn_custom_parallel(total_steps=100)")