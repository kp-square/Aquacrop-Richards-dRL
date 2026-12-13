import gymnasium as gym
import time
import numpy as np
from torch.optim import Adam
from torch.distributions import MultivariateNormal
import torch
import random
from concurrent.futures import ProcessPoolExecutor
from torch.optim.lr_scheduler import LinearLR
from multiprocessing import get_context
from datetime import datetime, timedelta
import json, optuna
ctx = get_context('spawn')
from collections import deque
import multiprocessing as mp

def get_action(actor, obs, deterministic=False, action_space_type='Box'):
    if action_space_type == 'Box':
        mean, std = actor(obs)

        if deterministic:
            return mean.detach().numpy(), 1.0, 0.0

        dist = torch.distributions.Normal(mean, std)
        action = dist.rsample()
        log_prob = dist.log_prob(action).sum(axis=-1)
        entropy = dist.entropy().sum(axis=-1)
    else:
        logits = actor(obs)

        if deterministic:
            return int(torch.argmax(logits).item()), 1.0, 0.0

        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

    return action.detach().numpy(), log_prob.detach(), entropy.detach()


def base_policy_action(obs):
    if obs[0] > 0.4 and obs[1] < 120 and sum([obs[8] + obs[10] + obs[12] + obs[14]]) < 10.0:
        return 1
    return 0


def validate_results(env, actor, num, seed, use_base_policy=False):
    if use_base_policy:
        env.normalize_obs = False
    env.random_init = False
    obs, _ = env.reset(options={'idx_year': num}, seed=num+seed)
    action_type = 'Box' if type(env.action_space) is gym.spaces.Box else 'Discrete'
    rewards = []
    done = False
    irr_results = {}
    while not done:
        if not use_base_policy:
            with torch.no_grad():
                action, log_probs, _ = get_action(actor, obs, True, action_type)
        else:
            action = base_policy_action(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        date = datetime(year=env.simcalyear, month=env.month, day=env.day) + timedelta(
            days=env.model._init_cond.dap - 1)
        if action_type == 'Box':
            irr_results[f'{date}'] = round(env.max_irr * action.item(), 2)
        else:
            irr_results[f'{date}'] = env.action_depths[int(action)]
        # logfile = f'../local_logs/{env.simcalyear}_{"richards" if env.use_richards else "aq"}_observations.txt'
        # with open(logfile, 'a') as f:
        #     mobs = [round(x, 3) for x in obs]
        #     f.write(f'{date}: {str(mobs)}\n')
        done = terminated or truncated
        if done:
            break
    env.random_init = True
    return env.simcalyear, sum(rewards), irr_results


def validate_results_field_irr(env, field_irr, num, seed):
    """Evaluate profit using the actual irrigation schedule applied in the field."""
    env.random_init = False
    obs, _ = env.reset(options={'idx_year': num}, seed=num + seed)
    action_type = 'Box' if type(env.action_space) is gym.spaces.Box else 'Discrete'
    rewards = []
    done = False
    irr_results = {}

    # Index field_irr by (month, day) for quick lookup
    irr_lookup = {}
    for _, row in field_irr.iterrows():
        key = (row['DATE'].month, row['DATE'].day)
        irr_lookup[key] = row['irr_depth']

    while not done:
        dap = env.model._init_cond.dap
        current_date = datetime(year=env.simcalyear, month=env.month, day=env.day) + timedelta(days=dap - 1)
        irr_depth = irr_lookup.get((current_date.month, current_date.day), 0.0)

        if action_type == 'Discrete':
            if env.action_set == 'binary':
                action = 1 if irr_depth > 0 else 0
            else:
                # find closest action_depth index
                action = int(np.argmin([abs(d - irr_depth) for d in env.action_depths]))
        else:
            action = np.array([np.clip(irr_depth / env.max_irr, 0.0, 1.0)], dtype=np.float32)

        obs, reward, terminated, truncated, _ = env.step(action)
        irr_depth = env.action_depths[int(action)]
        rewards.append(reward)
        irr_results[f'{current_date}'] = irr_depth
        done = terminated or truncated
        if done:
            break

    env.random_init = True
    return env.simcalyear, sum(rewards), irr_results


def run_episode_and_get_results(env, actor, critic, num, max_time_steps_per_episode, seed, deterministic):
    obs, _ = env.reset(options={'idx_year': num}, seed=num + seed)
    done = False
    ep_obs = []
    ep_acts = []
    ep_log_probs = []
    ep_rewards = []
    ep_vals = []
    ep_dones = []
    # hashes = [hashlib.md5(p.numpy().tobytes()).hexdigest() for p in actor.state_dict().values()]
    # checksum = hashlib.md5("".join(hashes).encode()).hexdigest()
    # print(f'Worker {num} model checksum: {checksum}')
    action_type = 'Box' if type(env.action_space) is gym.spaces.Box else 'Discrete'
    reward = 0.0
    for ep_t in range(max_time_steps_per_episode):
        ep_obs.append(obs)
        with torch.no_grad():
            action, log_probs, _ = get_action(actor, obs, deterministic, action_type)
            val = critic(obs).squeeze(-1)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        ep_dones.append(done)
        ep_rewards.append(reward)
        ep_acts.append(action)
        ep_log_probs.append(log_probs)
        ep_vals.append(val.item())
        if done:
            break

    ep_length = ep_t + 1
    return ep_obs, ep_acts, ep_rewards, ep_length, ep_log_probs, ep_dones, ep_vals


def worker_unpacker(params):
    seed = params[-1]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return run_episode_and_get_results(*params)


def val_worker_unpacker(params):
    seed = params[-1]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return validate_results(*params)


def field_irr_worker_unpacker(params):
    seed = params[-1]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return validate_results_field_irr(*params)


def env_worker(env_id, env, cmd_q, res_q):
    obs, _ = env.reset()
    done = False

    while True:
        cmd, data, reset_id = cmd_q.get()
        if cmd == "step":
            if done:
                transition_to_send = [None, 0, True]
            else:
                action = data
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                transition_to_send = (obs, reward, done)

            res_q.put(transition_to_send)

        elif cmd == "reset":
            obs, _ = env.reset(options={'idx_year': reset_id})
            done = False
            res_q.put(obs)

        elif cmd == "exit":
            break


def setup_workers(envs, names):
    num_workers = len(envs)
    processes = []  # list of (name, command_queue, result_queue)
    procs = []

    # Spawn p2–p6
    for i in range(num_workers):
        name = names[i]
        cmd_q = mp.Queue()
        res_q = mp.Queue()

        p = mp.Process(
            target=env_worker,
            args=(name, envs[i], cmd_q, res_q),
            name=name,
            daemon=True,
        )

        p.start()
        processes.append((name, cmd_q, res_q))
        procs.append(p)

    return processes, procs


def get_ga_actions(policy, observations, action_dim, action_type, decision_gap):
    """Get action from GA threshold policy."""
    actions = []
    for obs in observations:
        growth_stage_idx = obs[9:13].tolist().index(1)
        next_week_rain_norm = obs[13:13+decision_gap].sum() / decision_gap
        soil_moisture_depletion = obs[0]

        min_val = 0 if action_type == 'Discrete' else 0.01

        if soil_moisture_depletion > policy[growth_stage_idx] and next_week_rain_norm < policy[growth_stage_idx + 4]:
            if action_type == 'Discrete':
                actions.append(action_dim - 1)  # Irrigate max value
            else:
                actions.append(0.99)
        else:
            actions.append(min_val)  # Do not irrigate
    if action_type == 'Box':
        return torch.tensor(actions, dtype=torch.float).reshape(-1,1)
    return torch.tensor(actions, dtype=torch.float)


class PPO:
    def __init__(self, policy_class, critic_class, train_envs, **hyperparameters):
        assert (type(train_envs[0].observation_space) is gym.spaces.Box)
        assert (type(train_envs[0].action_space) is gym.spaces.Box or type(train_envs[0].action_space) is gym.spaces.Discrete)
        self.parallel = False
        self.use_richards = False

        self.batch_size = 64
        self.deterministic = False
        self.lamda = 0.98
        self.ent_coef = 0.01
        self.max_grad_norm = 0.5
        self.target_kl = None
        self.number_of_training_years = 16
        self.val_envs_n = 4
        self.total_years = 20
        self.validate_step = 1
        self.log_results = True
        self.train_envs_per_batch = 16
        self.model_type = 'ppo'
        self.finetune = False
        self.ga_policy = []
        self.use_behavior_cloning = False
        self.normalize_rewards = False
        self.expert_actions_controller = 0.997
        self.expert_actions_prob_init = 0.5
        self.bc_lambda_1 = 0.1
        self.bc_lambda_2 = 0.995
        self.mode = 'train'
        self.sirp_id = 136
        self.treatment_id = 6
        self.forecast = True

        self._init_hyperparameters(hyperparameters)

        self.val_years = self.total_years - self.number_of_training_years

        self.train_envs = train_envs

        if self.use_richards:
            self.model_type += '_richards'

        if self.finetune:
            self.model_type += '_ft'

        if self.use_behavior_cloning:
            self.model_type += '_bc'

        self.action_dim = 0

        self.obs_dim = train_envs[0].observation_space.shape[0]
        if type(train_envs[0].action_space) is gym.spaces.Box:
            self.action_dim = train_envs[0].action_space.shape[0]
        else:
            self.action_dim = train_envs[0].action_space.n

        if self.action_dim == 0:
            action_type = 'cont'
        elif self.action_dim == 2:
            action_type = 'bin'
        else:
            action_type = 'desc'

        fc = '' if self.forecast else '_no_forecast'
        self.actor_model_path = f'./ppo_exp/{self.seed}_d{self.days_to_irr}_{self.model_type}_{action_type}_{self.sirp_id}_{self.treatment_id}_actor{fc}.pth'
        self.critic_model_path = f'./ppo_exp/{self.seed}_d{self.days_to_irr}_{self.model_type}_{action_type}_{self.sirp_id}_{self.treatment_id}_critic{fc}.pth'
        self.log_file_path = f'./ppo_exp/{self.seed}_d{self.days_to_irr}_{self.model_type}_{action_type}_{self.sirp_id}_{self.treatment_id}_training_log{fc}.txt'
        self.result_file_path = f'./ppo_exp/{self.seed}_d{self.days_to_irr}_{self.model_type}_{action_type}_{self.sirp_id}_{self.treatment_id}_test_results{fc}.json'

        if self.mode == 'train':
            with open(self.log_file_path, 'w') as f:
                f.write(str(hyperparameters))
            
        self.action_space_type = 'Box' if type(train_envs[0].action_space) is gym.spaces.Box else 'Discrete'
        self.actor = policy_class(self.obs_dim, self.action_dim)  # predicts action probability
        self.critic = critic_class(self.obs_dim, 1)  # evaluates the action

        self.cov_var = torch.full(size=(self.action_dim,), fill_value=0.5)
        self.covariance_matrix = torch.diag(self.cov_var)
        self.counter = 0

        self.logger = {
            'delta_t': time.time_ns(),
            'time_steps_so_far': 0,
            'iterations_so_far': 0,
            'batch_length': [],
            'batch_returns': [],
            'actor_losses': [],
            'critic_losses': [],
            'entropies': [],
            'validation_reward': 0.0,
        }

    def rollout2(self, processes, names):
        batch_obs = []
        batch_acts = []
        batch_log_probs = []
        batch_rewards = []
        batch_lengths = []
        batch_done = []
        batch_vals = []
        without_replacement = [i % self.number_of_training_years for i in (range(self.train_envs_per_batch))]
        random.seed(self.counter)
        random.shuffle(without_replacement)

        if self.parallel:
            nprocs = len(processes)
            batch_obs_ = [[] for _ in range(nprocs)]
            batch_acts_ = [[] for _ in range(nprocs)]
            batch_log_probs_ = [[] for _ in range(nprocs)]
            batch_rewards = [[] for _ in range(nprocs)]
            batch_lengths = [0] * nprocs
            batch_done = [[] for _ in range(nprocs)]
            batch_vals = [[] for _ in range(nprocs)]

            try:
                for (_, cmd_q, _), reset_id in zip(processes, without_replacement):
                    cmd_q.put(("reset", 0, reset_id))
                obs = [res_q.get() for _, _, res_q in processes]
                proc_ids = list(range(nprocs))

                for _ in range(self.max_time_steps_per_episode):
                    if not proc_ids:
                        break

                    curr_obs = obs

                    with torch.no_grad():
                        actions, log_probs, _ = get_action(
                            self.actor, torch.Tensor(curr_obs), self.deterministic, self.action_space_type
                        )
                        vals = self.critic(torch.Tensor(curr_obs)).squeeze(-1)

                    # send only to active workers
                    for k, i in enumerate(proc_ids):
                        processes[i][1].put(("step", actions[k], without_replacement[i]))

                    new_obs = []
                    new_proc_ids = []

                    # receive only from active workers
                    for k, i in enumerate(proc_ids):
                        ob, reward, done = processes[i][2].get()

                        batch_lengths[i] += 1
                        batch_obs_[i].append(curr_obs[k])  # store s_t
                        batch_rewards[i].append(reward)
                        batch_done[i].append(done)
                        batch_acts_[i].append(actions[k])
                        batch_vals[i].append(vals[k])
                        batch_log_probs_[i].append(log_probs[k])

                        if not done:
                            new_proc_ids.append(i)
                            new_obs.append(ob)

                    proc_ids = new_proc_ids
                    obs = new_obs

            except KeyboardInterrupt:
                print("Caught KeyboardInterrupt, shutting down workers...")
                raise

            for i in range(len(batch_obs_)):
                batch_obs.extend(batch_obs_[i])
                batch_acts.extend(batch_acts_[i])
                batch_log_probs.extend(batch_log_probs_[i])

        else:
            for i, _num in enumerate(without_replacement):
                ep_obs, ep_acts, ep_rewards, ep_length, ep_log_probs, ep_dones, ep_vals \
                    = run_episode_and_get_results(self.train_envs[i], self.actor, self.critic, _num,
                                                  self.max_time_steps_per_episode, self.counter, self.deterministic)

                batch_obs.extend(ep_obs)
                batch_acts.extend(ep_acts)
                batch_rewards.append(ep_rewards)
                batch_lengths.append(ep_length)
                batch_log_probs.extend(ep_log_probs)
                batch_done.append(ep_dones)
                batch_vals.append(ep_vals)

        batch_obs = torch.from_numpy(np.array(batch_obs, dtype=np.float32))
        batch_acts = torch.from_numpy(np.array(batch_acts, dtype=np.float32))
        batch_log_probs = torch.from_numpy(np.array(batch_log_probs, dtype=np.float32))
        self.logger['batch_rewards'] = batch_rewards
        self.logger['batch_lengths'] = batch_lengths
        return (batch_obs, batch_acts, batch_log_probs, batch_rewards,
                batch_lengths, batch_vals, batch_done)

    def rollout(self):
        '''
        Method to collect episode rollouts. Note that the episode are guaranteed to reach the terminal state.
        Returns
        -------
        batch_obs : episode observations
        batch_acts : episode actions
        batch_log_probs: Log probability of actions
        batch_rewards: episode rewards
        batch_lengths: episode lengths
        batch_vals: episode values (critic values of observations)
        batch_done: Array of booleans to indicate if the state is terminal or not
        '''
        batch_obs = []
        batch_acts = []
        batch_log_probs = []
        batch_rewards = []
        batch_lengths = []
        batch_done = []
        batch_vals = []
        without_replacement = [i % self.number_of_training_years for i in (range(self.train_envs_per_batch))]
        random.seed(self.counter)
        random.shuffle(without_replacement)
        params = []
        if self.parallel:
            for i, _num in enumerate(without_replacement):
                params.append(
                    (self.train_envs[i], self.actor, self.critic, _num, self.max_time_steps_per_episode,
                     self.counter, self.deterministic))
            try:
                with ProcessPoolExecutor(mp_context=ctx) as executor:
                    # pass self.envs is list of env, self.actor is torch model, without_replacement is list of num, self.covariance_matrix is matrix, self.max_timesteps_per_episode is an integer
                    for ep_obs, ep_acts, ep_rewards, ep_length, ep_log_probs, ep_dones, ep_vals in executor.map(worker_unpacker, params):
                        batch_obs.extend(ep_obs)
                        batch_acts.extend(ep_acts)
                        batch_rewards.append(ep_rewards)
                        batch_lengths.append(ep_length)
                        batch_log_probs.extend(ep_log_probs)
                        batch_done.append(ep_dones)
                        batch_vals.append(ep_vals)

            except KeyboardInterrupt:
                print("Caught KeyboardInterrupt, shutting down workers...")
                executor.shutdown(wait=False, cancel_futures=True)
                raise

        else:
            for i, _num in enumerate(without_replacement):

                ep_obs, ep_acts, ep_rewards, ep_length, ep_log_probs, ep_dones, ep_vals \
                    = run_episode_and_get_results(self.train_envs[i], self.actor, self.critic, _num,
                                                  self.max_time_steps_per_episode, self.counter, self.deterministic)

                batch_obs.extend(ep_obs)
                batch_acts.extend(ep_acts)
                batch_rewards.append(ep_rewards)
                batch_lengths.append(ep_length)
                batch_log_probs.extend(ep_log_probs)
                batch_done.append(ep_dones)
                batch_vals.append(ep_vals)

        batch_obs = torch.from_numpy(np.array(batch_obs, dtype=np.float32))
        batch_acts = torch.from_numpy(np.array(batch_acts, dtype=np.float32))
        batch_log_probs = torch.from_numpy(np.array(batch_log_probs, dtype=np.float32))
        self.logger['batch_rewards'] = batch_rewards
        self.logger['batch_lengths'] = batch_lengths
        return (batch_obs, batch_acts, batch_log_probs, batch_rewards,
                batch_lengths, batch_vals, batch_done)

    def calculate_gae(self, rewards, values, dones):
        batch_advantages = []
        targets = []

        for ep_reward, ep_vals, ep_dones in zip(rewards, values, dones):
            advantages = []
            target = []
            last_adv = 0

            for t in reversed(range(len(ep_reward))):
                if not ep_dones[t]:
                    delta = ep_reward[t] + self.gamma * ep_vals[t+1] - ep_vals[t]
                else:
                    delta = ep_reward[t] - ep_vals[t]

                advantage = delta + self.gamma * self.lamda * (1 - ep_dones[t]) * last_adv
                advantages.append(advantage)
                target.append(advantage + ep_vals[t])
                last_adv = advantage

            targets.extend(target[::-1])
            batch_advantages.extend(advantages[::-1])

        return torch.tensor(batch_advantages, dtype=torch.float), torch.tensor(targets, dtype=torch.float)


    def evaluate(self, batch_obs, batch_acts):
        critic_values = self.critic(batch_obs).squeeze()

        if self.action_space_type == 'Box':
            mean, std = self.actor(batch_obs)
            dist = torch.distributions.Normal(mean, std)
            log_prob = dist.log_prob(batch_acts).sum(axis=-1)
            entropy = dist.entropy().sum(axis=-1)
        else:
            logits = self.actor(batch_obs)
            dist = torch.distributions.Categorical(logits=logits)
            log_prob = dist.log_prob(batch_acts)
            entropy = dist.entropy()

        return critic_values, log_prob, entropy, dist

    def evaluate_on_base_policy(self, use_test_envs):
        if use_test_envs:
            without_replacement = [self.number_of_training_years + (i % self.val_years) for i in
                                   (range(self.val_envs_n))]
        else:
            without_replacement = [i % self.number_of_training_years for i in (range(self.train_envs_per_batch))]

        rewards = []
        params = []
        all_irr_results = {}
        if self.parallel:
            for i, _num in enumerate(without_replacement):
                params.append(
                    (self.train_envs[i], self.actor, _num, self.seed + i, True))
            try:
                with ProcessPoolExecutor(mp_context=ctx) as executor:
                    # pass self.envs is list of env, self.actor is torch model, without_replacement is list of num, self.covariance_matrix is matrix, self.max_timesteps_per_episode is an integer
                    for simcalyear, reward, irr_results in executor.map(
                            val_worker_unpacker, params):
                        rewards.append(reward)
                        all_irr_results[simcalyear] = irr_results
            except KeyboardInterrupt:
                print("Caught KeyboardInterrupt, shutting down workers...")
                executor.shutdown(wait=False, cancel_futures=True)
                raise
        else:
            for i, _num in enumerate(without_replacement):
                simcalyear, reward, irr_results = validate_results(
                    self.train_envs[i],
                    self.actor, _num, self.seed + i, True)
                rewards.append(reward)
                all_irr_results[simcalyear] = irr_results

        avg_reward = sum(rewards) / max(1, len(rewards))
        max_reward = max(rewards)
        return avg_reward, max_reward, all_irr_results

    def evaluate_on_field_irrigation(self, field_irr, use_test_envs):
        if use_test_envs:
            without_replacement = [self.number_of_training_years + (i % self.val_years) for i in
                                   (range(self.val_envs_n))]
        else:
            without_replacement = [i % self.number_of_training_years for i in (range(self.train_envs_per_batch))]

        rewards = []
        rewards_yearly = {}
        params = []
        all_irr_results = {}
        test_results = {}
        if self.parallel:
            for i, _num in enumerate(without_replacement):
                params.append((self.train_envs[i], field_irr, _num, self.seed + i))
            try:
                with ProcessPoolExecutor(mp_context=ctx) as executor:
                    for simcalyear, reward, irr_results in executor.map(field_irr_worker_unpacker, params):
                        rewards.append(reward)
                        test_results[simcalyear] = {}
                        test_results[simcalyear]['irr'] = irr_results
                        test_results[simcalyear]['reward'] = reward
            except KeyboardInterrupt:
                print("Caught KeyboardInterrupt, shutting down workers...")
                executor.shutdown(wait=False, cancel_futures=True)
                raise
        else:
            for i, _num in enumerate(without_replacement):
                simcalyear, reward, irr_results = validate_results_field_irr(
                    self.train_envs[i], field_irr, _num, self.seed + i)
                rewards.append(reward)
                test_results[simcalyear] = {}
                test_results[simcalyear]['irr'] = irr_results
                test_results[simcalyear]['reward'] = reward
               
        with open(self.result_file_path, 'w') as f:
            json.dump(test_results, f, indent=2)
        avg_reward = sum(rewards) / max(1, len(rewards))
        max_reward = max(rewards)
        return avg_reward, max_reward, test_results

    def validate(self, log_results=False, allyears = False):
        self.actor.eval()
        self.critic.eval()
        without_replacement = [self.number_of_training_years + (i % self.val_years) for i in (range(self.val_envs_n))]
        if allyears:
            without_replacement = [i for i in range(self.number_of_training_years + self.val_years)]
        random.seed(self.counter)
        # random.shuffle(without_replacement)
        val_rewards = []
        params = []
        test_results = {}
        if self.parallel:
            for i, _num in enumerate(without_replacement):
                params.append(
                    (self.train_envs[i], self.actor, _num, self.seed + i))
            try:
                with ProcessPoolExecutor(mp_context=ctx) as executor:
                    # pass self.envs is list of env, self.actor is torch model, without_replacement is list of num, self.covariance_matrix is matrix, self.max_timesteps_per_episode is an integer
                    for simcalyear, reward, irr_results in executor.map(
                            val_worker_unpacker, params):
                        val_rewards.append(reward)
                        test_results[simcalyear] = {}
                        test_results[simcalyear]['irr'] = irr_results
                        test_results[simcalyear]['reward'] = reward
            except KeyboardInterrupt:
                print("Caught KeyboardInterrupt, shutting down workers...")
                executor.shutdown(wait=False, cancel_futures=True)
                raise
        else:
            for i, _num in enumerate(without_replacement):
                simcalyear, reward, irr_results = validate_results(
                    self.train_envs[i],
                    self.actor, _num, self.seed + i)
                val_rewards.append(reward)
                test_results[simcalyear] = {}
                test_results[simcalyear]['irr'] = irr_results
                test_results[simcalyear]['reward'] = reward
        if log_results:
            with open(self.result_file_path, 'w') as f:
                json.dump(test_results, f, indent=2)
        self.logger['validation_reward'] = sum(val_rewards)/max(1, len(val_rewards))
        self.actor.train()
        self.critic.train()

    def learn(self, total_time_steps, trial=None):
        print(f"Learning... Running {self.max_time_steps_per_episode} time steps per episode, ", end='')
        print(f"{self.train_envs_per_batch} episodes per batch for a total of {total_time_steps} time steps")
        all_rewards = []
        time_steps_so_far = 0
        timesteps_per_iter = (168//self.days_to_irr) * len(self.train_envs)

        self.actor_optim = Adam(self.actor.parameters(), lr=self.lr)
        self.critic_optim = Adam(self.critic.parameters(), lr=self.critic_lr)
        
        actor_sch = LinearLR(self.actor_optim, start_factor=1.0, end_factor=1e-2, total_iters=total_time_steps//timesteps_per_iter)
        critic_sch = LinearLR(self.critic_optim, start_factor=1.0, end_factor=1e-2, total_iters=total_time_steps//timesteps_per_iter)
        processes = None
        procs = None
        names = None

        if self.parallel:
            names = [f"env_{i + 1}" for i in range(len(self.train_envs))]
            processes, procs = setup_workers(self.train_envs, names)

        best_validation_reward = float('-inf')
        self.validate(log_results=False)

        bc_prob = self.expert_actions_prob_init
        # Training Loop
        while time_steps_so_far < total_time_steps:
            self.actor.eval()
            self.critic.eval()
            # if len(self.val_envs) > 0 and self.counter % self.validate_step == 0:
            #     self.validate()

            (batch_obs, batch_acts, batch_log_probs, batch_rewards, batch_length,
             batch_vals, batch_dones) = self.rollout2(processes, names)

            self.actor.train()
            self.critic.train()
            time_steps_so_far += np.sum(batch_length)

            self.logger['time_steps_so_far'] = time_steps_so_far
            self.logger['iterations_so_far'] = self.counter

            # critic_values, _ = self.evaluate(batch_obs, batch_acts)
            # advantages = batch_rewards_to_go - critic_values.detach()
            advantages, targets = self.calculate_gae(batch_rewards, batch_vals, batch_dones)

            # normalize the advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-10)

            current_max_advantage = max(0.0, advantages.max().item())
            bc_weight = self.bc_lambda_1 * (self.bc_lambda_2 ** self.counter) * current_max_advantage

            bc_warmup_timesteps = 10000

            total_samples = advantages.size(0)
            assert (total_samples > self.batch_size)
            indices = np.arange(total_samples)

            for _ in range(self.update_epochs):
                actor_losses = []
                critic_losses = []
                approx_kls = []
                entropy_vals = []

                np.random.shuffle(indices)

                # Calculate how many full batches we can make
                n_full_batches = total_samples // self.batch_size

                # Calculate the cutoff point
                cutoff = n_full_batches * self.batch_size

                # Discard the extra indices
                valid_indices = indices[:cutoff]
                epoch = 1
                for start in range(0, cutoff, self.batch_size):
                    end = start + self.batch_size
                    batch_idx = valid_indices[start:end]

                    mb_obs = batch_obs[batch_idx]
                    mb_acts = batch_acts[batch_idx]
                    mb_log_probs = batch_log_probs[batch_idx]
                    mb_adv = advantages[batch_idx]
                    mb_targets = targets[batch_idx]

                    bc_loss = torch.tensor(0.0)

                    if self.use_behavior_cloning and time_steps_so_far > bc_warmup_timesteps and bc_prob > random.random():
                        #if time_steps_so_far % 2 == 0:
                        expert_acts = get_ga_actions(self.ga_policy, mb_obs, self.action_dim, self.action_space_type, self.days_to_irr)
                        _, ga_log_probs, _, dist = self.evaluate(mb_obs, expert_acts)
                        logits = dist.logits
                        criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.30)
                        bc_loss = criterion(logits, expert_acts.long()) * bc_weight

                    critic_values, curr_log_probs, entropy, _ = self.evaluate(mb_obs, mb_acts)
                    log_ratios = curr_log_probs - mb_log_probs
                    ratios = torch.exp(log_ratios)

                    # Log KL for early stopping check
                    with torch.no_grad():
                        # Calculate approx_kl
                        approx_kl = ((ratios - 1) - log_ratios).mean()
                        approx_kls.append(approx_kl.item())

                    # --- ACTOR LOSS ---
                    actor_loss_1 = ratios * mb_adv
                    actor_loss_2 = torch.clamp(ratios, 1 - self.clip, 1 + self.clip) * mb_adv
                    L_clipped = -torch.min(actor_loss_1, actor_loss_2).mean()
                    entropy_loss = entropy.mean()
                    entropy_vals.append(entropy_loss.item())

                    # if behavior cloning is being used bc_loss is non-zero else it's zero
                    actor_loss = L_clipped + bc_loss - self.ent_coef * entropy_loss
                    
                    # --- CRITIC LOSS ---
                    critic_loss = torch.nn.MSELoss()(critic_values.squeeze(), mb_targets)

                    # --- UPDATES ---
                    self.actor_optim.zero_grad()
                    actor_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                    self.actor_optim.step()

                    self.critic_optim.zero_grad()
                    critic_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                    self.critic_optim.step()
                    epoch += 1

                    actor_losses.append(actor_loss.detach())
                    critic_losses.append(critic_loss.detach())

                # 4. KL CHECK (At end of Epoch)
                # Check mean KL of the entire epoch we just finished
                if self.target_kl and np.mean(approx_kls[-len(valid_indices) // self.batch_size:]) > self.target_kl:
                    print(f"Early stopping at epoch {epoch} due to KL")
                    break

                self.logger['actor_losses'].append(actor_losses)
                self.logger['critic_losses'].append(critic_losses)
                self.logger['entropies'].append(entropy_vals)

            if self.log_results:
                self._log_summary()

            self.counter += 1

            actor_sch.step()
            critic_sch.step()
            bc_prob = self.expert_actions_prob_init * self.expert_actions_controller ** self.counter

            if self.counter % 5 == 0:
                self.validate(log_results=False)

            if self.logger['validation_reward'] > best_validation_reward and self.log_results:
                best_validation_reward = self.logger['validation_reward']
                torch.save(self.actor.state_dict(), self.actor_model_path)
                torch.save(self.critic.state_dict(), self.critic_model_path)
                
            avg_ep_rewards = np.mean([np.sum(ep_rewards) for ep_rewards in self.logger['batch_rewards']])
            all_rewards.append(avg_ep_rewards)

            # OPTUNA PRUNING BLOCK
            if trial is not None:
                # Report the reward at the current step/epoch
                trial.report(self.logger['validation_reward'], step=time_steps_so_far)

                # Check if the trial should be killed
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

            self.logger['batch_rewards'] = []
            self.logger['batch_lengths'] = []
            self.logger['actor_losses'] = []
            self.logger['critic_losses'] = []
            self.logger['entropies'] = []

        if self.log_results:
            self.actor.load_state_dict(torch.load(self.actor_model_path))
            self.validate(log_results=True)

        if processes:
            for (_, cmd_q, _), reset_id in zip(processes, range(len(processes))):
                cmd_q.put(("exit", 0, reset_id))

            for p in procs:
                p.join()

        return self.logger['validation_reward']

    def _init_hyperparameters(self, hyperparameters):
        self.train_envs_per_batch = 1
        self.max_time_steps_per_episode = 200
        self.update_epochs = 10
        self.lr = 0.005
        self.critic_lr = 1e-3
        self.gamma = 0.95
        self.clip = 0.2

        self.seed = 45
        self.save_freq = 10
        self.days_to_irr = 7  # default irrigation interval

        for param, val in hyperparameters.items():
            setattr(self, param, val)

        if self.seed is not None:
            assert (type(self.seed) is int)

            random.seed(self.seed)
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)

            if torch.cuda.is_available():
                torch.cuda.manual_seed(self.seed)
                torch.cuda.manual_seed_all(self.seed)

            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            print(f"Successfully set seed to {self.seed}")

    def _log_summary(self):
        delta_t = self.logger['delta_t']
        self.logger['delta_t'] = time.time_ns()
        delta_t = (self.logger['delta_t'] - delta_t) / 1e9
        delta_t = str(round(delta_t, 2))

        multiplier = 1
        if self.normalize_rewards:
            multiplier = 100

        t_so_far = self.logger['time_steps_so_far']
        i_so_far = self.logger['iterations_so_far']
        avg_ep_lens = np.mean(self.logger['batch_lengths'])
        avg_ep_rewards = np.mean([np.sum(ep_rewards) for ep_rewards in self.logger['batch_rewards']]) * multiplier
        max_reward = np.max([np.sum(ep_rewards) for ep_rewards in self.logger['batch_rewards']]) * multiplier
        avg_actor_loss = np.mean([np.mean(losses) for losses in self.logger['actor_losses']])
        avg_critic_loss = np.mean([np.mean(losses) for losses in self.logger['critic_losses']])
        avg_validation_reward = self.logger['validation_reward'] * multiplier
        avg_entropy = np.mean([np.mean(entropy) for entropy in self.logger['entropies']])

        # Round decimal places for more aesthetic logging messages
        avg_ep_lens = str(round(avg_ep_lens, 2))
        avg_ep_rewards = str(round(avg_ep_rewards, 2))
        avg_actor_loss = str(round(avg_actor_loss, 5))
        avg_critic_loss = str(round(avg_critic_loss, 5))
        avg_entropy = str(round(avg_entropy, 4))

        log_file = open(self.log_file_path, "a")

        # Print logging statements
        print(file=log_file, flush=True)
        print(f"-------------------- Iteration #{i_so_far} --------------------", file=log_file, flush=True)
        print(f"Average Episodic Length: {avg_ep_lens}", file=log_file, flush=True)
        print(f"Average Episodic Return: {avg_ep_rewards}", file=log_file, flush=True)
        print(f"Average Validation Return: {avg_validation_reward}", file=log_file, flush=True)
        print(f"Maximum Episodic Return: {max_reward}", file=log_file, flush=True)
        print(f"Average Actor Loss: {avg_actor_loss}", file=log_file, flush=True)
        print(f"Average Critic Loss: {avg_critic_loss}", file=log_file, flush=True)
        print(f"Entropy: {avg_entropy}", file=log_file, flush=True)
        print(f"Time steps So Far: {t_so_far}", file=log_file, flush=True)
        print(f"Iteration took: {delta_t} secs", file=log_file, flush=True)
        print(f"------------------------------------------------------", file=log_file, flush=True)
        print(file=log_file, flush=True)
