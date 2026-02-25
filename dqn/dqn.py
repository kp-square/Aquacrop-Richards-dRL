import gymnasium as gym
import time
import numpy as np
from torch.optim import Adam
import torch
import random
from concurrent.futures import ProcessPoolExecutor
import hashlib
from multiprocessing import get_context
from .buffer import ReplayBuffer
from datetime import datetime, timedelta
import json
from torch.optim.lr_scheduler import ExponentialLR
from collections import deque
ctx = get_context('spawn')


def validate_results(env, actor, num, seed, use_base_policy=False):
    """Run validation episode and return results."""
    if use_base_policy:
        env.normalize_obs = False
    env.random_init = False
    obs, _ = env.reset(options={'idx_year': num}, seed=num + seed)
    action_type = 'Box' if type(env.action_space) is gym.spaces.Box else 'Discrete'
    rewards = []
    done = False
    irr_results = {}

    while not done:
        if not use_base_policy:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                q_values = actor(obs_tensor)
                action = torch.argmax(q_values, dim=1).cpu().numpy()
        else:
            # Base policy fallback
            if obs[0] > 0.4 and obs[1] < 120 and sum([obs[8] + obs[10] + obs[12] + obs[14]]) < 10.0:
                action = 1
            else:
                action = 0

        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)

        date = datetime(year=env.simcalyear, month=env.month, day=env.day) + timedelta(
            days=env.model._init_cond.dap - 1)
        if action_type == 'Box':
            irr_results[f'{date}'] = round(env.max_irr * float(action), 2)
        else:
            irr_results[f'{date}'] = env.action_depths[int(action)]

        done = terminated or truncated
        if done:
            break

    env.random_init = True
    return env.simcalyear, sum(rewards), irr_results



def val_worker_unpacker(params):
    seed = params[-1]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return validate_results(*params)


def run_episode_and_get_results(env, action, cum_reward, last_done, num, seed):
    if last_done:
        obs, _ = env.reset(options={'idx_year': num}, seed=num + seed)
        return env, obs, 0, 0.0, 0.0, False
    else:
        obs, reward, terminated, truncated, _ = env.step(action)
        cum_reward += reward
        return env, obs, action, reward, cum_reward, terminated or truncated


def worker_unpacker(params):
    seed = params[-1]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return run_episode_and_get_results(*params)


def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)


class DQN:
    def __init__(self, qnetwork, train_envs, test_envs, **hyperparameters):
        assert (type(train_envs[0].observation_space) is gym.spaces.Box)
        assert (type(train_envs[0].action_space) is gym.spaces.Discrete)
        self.parallel = False
        self.use_richards = False

        self.device = 'cpu'
        self.batch_size = 64
        self.deterministic = False
        self.tau = 1.0
        self.train_frequency = 16
        self.target_network_frequency = 1
        self.number_of_training_years = 16
        self.val_envs_n = 4
        self.total_years = 20
        self.validate_step = 1
        self.log_results = True
        self.start_epsilon = 1.0
        self.end_epsilon = 0.1
        self.exploration_fraction = 0.5
        self.max_grad_norm = 0.5
        self.seed = 1
        self.start_time_steps = 1000
        self.n_step_td = 1
        self.model_type = 'dqn'
        self.days_to_irr = 7
        self.buffer_size = 100000
        self.train_time_steps = 300_000
        self._init_hyperparameters(hyperparameters)

        self.val_years = self.total_years - self.number_of_training_years

        self.train_envs = train_envs
        self.test_envs = test_envs

        self.obs_dim = train_envs[0].observation_space.shape[0]

        if self.use_richards:
            self.model_type += '_richards'

        self.model_path = f'./{self.seed}_d{self.days_to_irr}_{self.model_type}.pth'
        self.log_path = f"{self.seed}_d{self.days_to_irr}_{self.model_type}_training_log.txt"
        self.eval_results_path = f'{self.seed}_d{self.days_to_irr}_{self.model_type}_test_results.json'

        if type(train_envs[0].action_space) is gym.spaces.Box:
            self.action_dim = train_envs[0].action_space.shape[0]
        else:
            self.action_dim = train_envs[0].action_space.n

        self.action_space_type = 'Box' if type(train_envs[0].action_space) is gym.spaces.Box else 'Discrete'

        self.q_network = qnetwork(self.obs_dim, self.action_dim)  # predicts action probability
        self.target_network = qnetwork(self.obs_dim, self.action_dim)  # evaluates the action

        self.optimizer = Adam(self.q_network.parameters(), lr=self.lr)
        self.scheduler = ExponentialLR(self.optimizer, gamma=0.9995)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.rb = ReplayBuffer(self.buffer_size, (self.obs_dim,), device='cpu')

        self.counter = 0

        self.logger = {
            'delta_t': time.time_ns(),
            'time_steps_so_far': 0,
            'iterations_so_far': 0,
            'episode_rewards': [],
            'td_loss_val': 0,
            'q_values': 0,
            'validation_reward': 0
        }


    def run_evaluation(self, final_eval=False):
        obs = []
        episode_rewards = []

        without_replacement = [self.number_of_training_years + (i % self.val_years) for i in (range(self.val_envs_n))]
        random.seed(self.seed)
        random.shuffle(without_replacement)

        irr_results = {}

        for i, _num in enumerate(without_replacement):
            ob, _ = self.test_envs[i].reset(options={'idx_year': _num})
            obs.append(ob)
            irr_results[self.test_envs[i].simcalyear] = {}
            #weather_obs.append(weather_df)
        dones = [False] * len(obs)
        cum_rewards = [0] * len(obs)
        # Training Loop
        while True:
            q_values = self.q_network(torch.Tensor(obs).to(self.device))
            actions = torch.argmax(q_values, dim=1).cpu().numpy()

            for env_id, act in enumerate(actions):
                env = self.test_envs[env_id]
                date = datetime(year=env.simcalyear, month=env.month, day=env.day) + timedelta(days=env.model._init_cond.dap-1)
                irr_results[env.simcalyear][f'{date}'] = env.action_depths[int(act)]

            (next_obs, rewards, cum_rewards, acts, next_dones) = self.run_val_envs_step(actions, cum_rewards, dones)

            for i, done in enumerate(next_dones):
                if done:
                    episode_rewards.append(cum_rewards[i])
                    _, _ = self.test_envs[i].reset(options={'idx_year': _num})
            obs = next_obs

            if len(episode_rewards) == self.val_envs_n:
                break

        self.logger['validation_reward'] = np.mean(episode_rewards)
        if final_eval:
            with open(self.eval_results_path, 'w') as f:
                json.dump(irr_results, f, indent=2)


    def validate(self, log_results=False, allyears=False):
        """Run validation episodes."""
        self.q_network.eval()
        without_replacement = [self.number_of_training_years + (i % self.val_years) for i in range(self.val_envs_n)]
        if allyears:
            without_replacement = [i for i in range(self.number_of_training_years + self.val_years)]

        val_rewards = []
        test_results = {}

        if self.parallel:
            params = []
            for i, _num in enumerate(without_replacement):
                params.append((self.test_envs[i], self.q_network, _num, self.seed + i))
            try:
                with ProcessPoolExecutor(mp_context=ctx) as executor:
                    for simcalyear, reward, irr_results in executor.map(val_worker_unpacker, params):
                        val_rewards.append(reward)
                        test_results[simcalyear] = {'irr': irr_results, 'reward': reward}
            except KeyboardInterrupt:
                print("Caught KeyboardInterrupt, shutting down workers...")
                executor.shutdown(wait=False, cancel_futures=True)
                raise
        else:
            for i, _num in enumerate(without_replacement):
                simcalyear, reward, irr_results = validate_results(
                    self.test_envs[i], self.q_network, _num, self.seed + i
                )
                val_rewards.append(reward)
                test_results[simcalyear] = {'irr': irr_results, 'reward': reward}

        if log_results:
            with open(f'{self.seed}_d{self.days_to_irr}_{self.model_type}_test_results.json', 'w') as f:
                json.dump(test_results, f, indent=2)

        self.logger['validation_reward'] = sum(val_rewards) / max(1, len(val_rewards))
        self.q_network.train()




    def run_envs_step(self, actions, cum_rewards, terminated):
        without_replacement = [i % self.number_of_training_years for i in (range(self.train_envs_per_batch))]
        random.seed(self.counter)
        random.shuffle(without_replacement)
        observations = []
        acts = []
        dones = []
        params = []
        updated_envs = []
        rewards = []
        new_cum_rewards = []
        if self.parallel:
            for i, _num in enumerate(without_replacement):
                params.append(
                    (self.train_envs[i], actions[i], cum_rewards[i], terminated[i], _num,
                     self.seed))
            try:
                with ProcessPoolExecutor() as executor:
                    # pass self.envs is list of env, without_replacement is list of num
                    for updated_env, obs, act, reward, cum_reward, done in executor.map(
                            worker_unpacker, params):
                        updated_envs.append(updated_env)
                        observations.append(obs)
                        rewards.append(reward)
                        new_cum_rewards.append(cum_reward)
                        acts.append(act)
                        dones.append(done)

                self.train_envs = updated_envs
            except KeyboardInterrupt:
                print("Caught KeyboardInterrupt, shutting down workers...")
                executor.shutdown(wait=False, cancel_futures=True)
                raise

        else:
            for i, _num in enumerate(without_replacement):
                _, obs, act, reward, cum_reward, done = run_episode_and_get_results(self.train_envs[i], actions[i], cum_rewards[i], terminated[i], _num, self.seed)

                observations.append(obs)
                rewards.append(reward)
                new_cum_rewards.append(cum_reward)
                acts.append(act)
                dones.append(done)

        return observations, rewards, new_cum_rewards, acts, dones

    def run_val_envs_step(self, actions, cum_rewards, terminated):
        observations = []
        rewards = []
        acts = []
        dones = []
        params = []
        updated_envs = []
        new_cum_rewards = []
        val_envs = self.train_envs[:self.val_envs_n]
        for i in range(self.val_envs_n):
            params.append(
                (val_envs[i], actions[i], cum_rewards[i], terminated[i], i,
                 self.seed))
        if self.parallel:
            try:
                with ProcessPoolExecutor() as executor:
                    # pass self.envs is list of env, without_replacement is list of num
                    for env_updated, obs, act, reward, cum_reward, done in executor.map(
                            worker_unpacker, params):
                        updated_envs.append(env_updated)
                        observations.append(obs)
                        rewards.append(reward)
                        new_cum_rewards.append(cum_reward)
                        acts.append(act)
                        dones.append(done)

                    val_envs = updated_envs
                    self.train_envs[:self.val_envs_n] = val_envs

            except KeyboardInterrupt:
                print("Caught KeyboardInterrupt, shutting down workers...")
                executor.shutdown(wait=False, cancel_futures=True)
                raise
        else:
            for i in range(self.val_envs_n):
                _, obs, act, reward, cum_reward, done = run_episode_and_get_results(
                    val_envs[i], actions[i], cum_rewards[i], terminated[i], i, self.seed
                )
                observations.append(obs)
                rewards.append(reward)
                new_cum_rewards.append(cum_reward)
                acts.append(act)
                dones.append(done)

        return observations, rewards, new_cum_rewards, acts, dones


    def learn(self, total_time_steps):
        print(f"{self.train_envs_per_batch} episodes per batch for a total of {total_time_steps} time steps")

        time_steps_so_far = 0
        episode_rewards = deque(maxlen=48)
        obs = []
        best_val_reward= -float('inf')

        # reset environments
        without_replacement = [i % self.number_of_training_years for i in (range(self.train_envs_per_batch))]
        random.shuffle(without_replacement)
        for i, _num in enumerate(without_replacement):
            ob, _ = self.train_envs[i].reset(options={'idx_year': _num})
            obs.append(ob)

        dones = [False] * len(obs)
        cum_rewards = [0] * len(obs)
        state_queue = [deque(maxlen = self.n_step_td+1) for _ in range(len(obs))]
        action_queue = [deque(maxlen=self.n_step_td) for _ in range(len(obs))]
        reward_queue = [deque(maxlen=self.n_step_td) for _ in range(len(obs))]
        dones_queue = [deque(maxlen=self.n_step_td) for _ in range(len(obs))]

        # Training Loop
        while time_steps_so_far < total_time_steps:
            self.epsilon = linear_schedule(self.start_epsilon, self.end_epsilon,
                                           self.exploration_fraction * total_time_steps, time_steps_so_far)

            if random.random() < self.epsilon:
                actions = np.random.randint(0, self.action_dim, size=len(obs))
            else:
                q_values = self.q_network(torch.Tensor(obs).to(self.device))
                actions = torch.argmax(q_values, dim=1).cpu().numpy()

            # if self.counter % self.validate_step == 0:
            #     self.validate()

            (next_obs, rewards, cum_rewards, acts, next_dones) = self.run_envs_step(actions, cum_rewards, dones)

            log_updates = False
            for i, done in enumerate(next_dones):
                if done:
                    episode_rewards.append(cum_rewards[i])

            for i in range(len(next_obs)):
                if not dones[i]:
                    if len(state_queue[i]) == 0:
                        state_queue[i].append(obs[i])
                    action_queue[i].append(acts[i])
                    reward_queue[i].append(rewards[i])
                    dones_queue[i].append(next_dones[i])
                    state_queue[i].append(next_obs[i])

                    if len(state_queue[i]) == self.n_step_td+1:
                        G = sum(self.gamma**j * reward_queue[i][j] for j in range(self.n_step_td))
                        self.rb.add(
                            state=state_queue[i][0],
                            action=action_queue[i][0],
                            reward=G,
                            next_state=state_queue[i][-1],
                            done=dones_queue[i][-1],
                        )
                        if dones_queue[i][-1]:
                            for k in range(1, self.n_step_td):
                                remaining_steps = self.n_step_td - k
                                G = sum(self.gamma ** j * reward_queue[i][k+j] for j in range(remaining_steps))
                                self.rb.add(
                                    state=state_queue[i][k],
                                    action=action_queue[i][k],
                                    reward=G,
                                    next_state=state_queue[i][-1],
                                    done=True,
                                )
                            state_queue[i].clear()
                            action_queue[i].clear()
                            reward_queue[i].clear()
                            dones_queue[i].clear()

            obs = next_obs
            dones = next_dones

            if time_steps_so_far > self.start_time_steps and len(self.rb) > 0:
                if time_steps_so_far % self.train_frequency == 0:
                    data = self.rb.sample(
                        batch_size=self.batch_size
                    )
                    with torch.no_grad():
                        best_actions = self.q_network(data['next_state']).argmax(dim=1)
                        q_values_from_target = self.target_network(data['next_state'])
                        target_q = q_values_from_target.gather(1, best_actions.unsqueeze(1)).squeeze()
                        td_target = data['reward'] + (self.gamma ** self.n_step_td) * target_q * (1 - data['done'].float())

                    old_val = self.q_network(data['state']).gather(1, data['action'].unsqueeze(1)).squeeze()
                    loss = torch.nn.MSELoss()(td_target, old_val)

                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    if self.counter % 10 == 0:
                        self.scheduler.step()

                    self.logger['time_steps_so_far'] = time_steps_so_far
                    self.logger['td_loss_val'] = loss.item()
                    self.logger['q_values'] = old_val.mean().item()
                    self.logger['episode_rewards'] = list(episode_rewards.copy())
                    self.logger['epsilon'] = self.epsilon

                    self.counter += 1

                    if self.log_results and self.counter % 25 == 0:
                        self._log_summary()

                if time_steps_so_far % self.target_network_frequency == 0:
                    for target_params, q_params in zip(self.target_network.parameters(), self.q_network.parameters()):
                        target_params.data.copy_(
                            self.tau * q_params.data + (1.0 - self.tau) * target_params.data
                        )

                if self.counter % 25 == 0:
                    self.validate()

                    if self.log_results and self.logger['validation_reward'] > best_val_reward:
                        best_val_reward = self.logger['validation_reward']
                        torch.save(self.q_network.state_dict(), self.model_path)

            time_steps_so_far += len(obs)

        if self.log_results:
            self.q_network.load_state_dict(torch.load(self.model_path))
            self.validate(log_results=True)


    def _init_hyperparameters(self, hyperparameters):
        self.train_envs_per_batch = 1
        self.lr = 0.005
        self.gamma = 0.95

        self.seed = 45
        self.save_freq = 10

        for param, val in hyperparameters.items():
            setattr(self, param, val)

        self.n_step_td = max(1, int(self.n_step_td))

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

        t_so_far = self.logger['time_steps_so_far']
        i_so_far = self.counter
        episode_rewards = self.logger['episode_rewards']
        if len(episode_rewards) > 0:
            avg_ep_rewards = np.mean(episode_rewards)
            max_reward = np.max(episode_rewards)
        else:
            avg_ep_rewards = float("nan")
            max_reward = float("nan")
        td_val_loss = self.logger['td_loss_val']
        q_values = self.logger['q_values']
        avg_validation_reward = self.logger['validation_reward']

        # de-normalize
        avg_ep_rewards = avg_ep_rewards * 100
        avg_validation_reward = avg_validation_reward * 100
        max_reward = max_reward * 100

        # Round decimal places for more aesthetic logging messages
        avg_ep_rewards = str(round(avg_ep_rewards, 2)) if not np.isnan(avg_ep_rewards) else "N/A"
        max_reward = str(round(max_reward, 2)) if not np.isnan(max_reward) else "N/A"
        td_val_loss = str(round(td_val_loss, 5))
        q_values = str(round(q_values, 5))

        log_file = open(self.log_path, "a")

        # Print logging statements
        print(file=log_file, flush=True)
        print(f"-------------------- Iteration #{self.counter} --------------------", file=log_file, flush=True)
        print(f"Average Episodic Return: {avg_ep_rewards}", file=log_file, flush=True)
        print(f"Average Validation Return: {avg_validation_reward}", file=log_file, flush=True)
        print(f"Maximum Episodic Return: {max_reward}", file=log_file, flush=True)
        print(f"Td value loss: {td_val_loss}", file=log_file, flush=True)
        print(f"Q values: {q_values}", file=log_file, flush=True)
        print(f"Epsilon: {self.epsilon}", file=log_file, flush=True)
        print(f"Time steps So Far: {t_so_far}", file=log_file, flush=True)
        print(f"Iteration took: {delta_t} secs", file=log_file, flush=True)
        print(f"------------------------------------------------------", file=log_file, flush=True)
        print(file=log_file, flush=True)

        # Reset batch-specific logging data
        self.logger['episode_rewards'] = []
