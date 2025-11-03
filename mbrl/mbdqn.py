import gymnasium as gym
import time
import numpy as np
from torch.optim import Adam
import torch
import random
from concurrent.futures import ProcessPoolExecutor
import hashlib
from multiprocessing import get_context
from buffer import ReplayBuffer
from dynamics_env import step_dynamic, train_dynamics_model
from dynamics_model import DynamicsModel
from datetime import datetime, timedelta
import json
ctx = get_context('spawn')


def run_episode_and_get_results(env, action, last_done, num, seed):
    if last_done:
        obs, _ = env.reset(options={'idx_year': num}, seed=num + seed)
        return env, obs, None, 0.0, False
    else:
        obs, reward, terminated, truncated, _ = env.step(action)
        return env, obs, action, reward, terminated or truncated

def run_episode_and_get_results_dynamic(env, model, state, action, last_done, num, seed, dap):
    if last_done or dap > 170:
        state, _ = env.reset(options={'idx_year': num}, seed=num + seed)
        obs, weather_ob = state
        return obs, None, 0.0, False, 1
    else:
        obs, reward, terminated = step_dynamic(env, model, state, action, dap)
        return obs, action, reward, terminated, dap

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

class MBDQN:
    def __init__(self, qnetwork, train_envs, val_envs, **hyperparameters):
        assert (type(train_envs[0].observation_space) is gym.spaces.Box)
        assert (type(train_envs[0].action_space) is gym.spaces.Discrete)
        self.parallel = False
        self.use_richards = False

        self.device = 'cpu'
        self.batch_size = 256
        self.deterministic = False
        self.tau = 1.0
        self.train_frequency = 4
        self.target_network_frequency = 2
        self.number_of_training_years = 16
        self.val_envs_n = 4
        self.total_years = 20
        self.validate_step = 1
        self.start_epsilon = 1.0
        self.end_epsilon = 0.05
        self.exploration_fraction = 0.5
        self.seed = 1
        self.start_time_steps = 1000
        self.train_dynamics_model = 32
        self.start_using_dynamics_model = 1000
        self.real_env_freq = 1000
        self.dynamic_env_freq = 2000
        self.model_type = 'mbdqn'

        self._init_hyperparameters(hyperparameters)

        self.val_years = self.total_years - self.number_of_training_years

        self.train_envs = train_envs
        self.val_envs = val_envs

        self.obs_dim = train_envs[0].observation_space.shape[0]

        if self.use_richards:
            self.model_type += '_richards'

        if type(train_envs[0].action_space) is gym.spaces.Box:
            self.action_dim = train_envs[0].action_space.shape[0]
        else:
            self.action_dim = train_envs[0].action_space.n

        self.action_space_type = 'Box' if type(train_envs[0].action_space) is gym.spaces.Box else 'Discrete'

        self.q_network = qnetwork(self.obs_dim, self.action_dim)  # predicts action probability
        self.target_network = qnetwork(self.obs_dim, self.action_dim)  # evaluates the action

        self.optimizer = Adam(self.q_network.parameters(), lr=self.lr)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.rb = ReplayBuffer(10000, (self.obs_dim,), device='cpu')
        multiplier = 1
        if self.use_richards:
            multiplier = 24
        self.train_buffer = ReplayBuffer(10000, state_shape=(self.obs_dim,), ext_obs_shape=(7 * multiplier,2))

        self.model = DynamicsModel(2,7*multiplier, self.obs_dim)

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


    def run_evaluation(self):
        obs = []
        episode_rewards = []

        without_replacement = [self.number_of_training_years + (i % self.val_years) for i in (range(self.val_envs_n))]
        random.seed(self.seed)
        random.shuffle(without_replacement)

        irr_results = {}

        for i, _num in enumerate(without_replacement):
            state, _ = self.val_envs[i].reset(options={'idx_year': _num})
            ob, weather_df = state
            obs.append(ob)
            irr_results[self.val_envs[i].simcalyear] = {}
            #weather_obs.append(weather_df)
        dones = [False] * len(self.val_envs)
        # Training Loop
        while True:
            q_values = self.q_network(torch.Tensor(obs).to(self.device))
            actions = torch.argmax(q_values, dim=1).cpu().numpy()

            for env_id, act in enumerate(actions):
                env = self.val_envs[env_id]
                date = datetime(year=env.simcalyear, month=env.month, day=env.day) + timedelta(days=env.model._init_cond.dap-1)
                irr_results[env.simcalyear][f'{date}'] = env.action_depths[int(act)]

            (next_state, rewards, acts, next_dones) = self.run_val_envs_step(actions, dones)
            next_obs = [x[0] for x in next_state]

            for i, done in enumerate(next_dones):
                if done:
                    episode_rewards.append(rewards[i])
            obs = next_obs

            if len(episode_rewards) == len(self.val_envs):
                break

        with open(f'{self.seed}_{self.model_type}_test_results.json', 'w') as f:
            json.dump(irr_results, f, indent=2)



    def run_dynamic_envs_step(self, states, actions, terminated, daps):
        without_replacement = [i % self.number_of_training_years for i in (range(self.train_envs_per_batch))]
        random.seed(self.counter)
        random.shuffle(without_replacement)
        observations = []
        rewards = []
        acts = []
        dones = []
        daps_new = []
        for i, _num in enumerate(without_replacement):
            obs, act, reward, done, dap = run_episode_and_get_results_dynamic(self.train_envs[i], self.model, states[i], actions[i], terminated[i],
                                                                 _num, self.seed + i, daps[i])

            observations.append(obs)
            rewards.append(reward)
            acts.append(act)
            dones.append(done)
            daps_new.append(dap)
        return observations, rewards, acts, dones, daps_new


    def run_envs_step(self, actions, terminated):
        without_replacement = [i % self.number_of_training_years for i in (range(self.train_envs_per_batch))]
        random.seed(self.counter)
        random.shuffle(without_replacement)
        observations = []
        rewards = []
        acts = []
        dones = []
        params = []
        updated_envs = []
        if self.parallel:
            for i, _num in enumerate(without_replacement):
                params.append(
                    (self.train_envs[i], actions[i], terminated[i], _num,
                     self.seed + i))
            try:
                with ProcessPoolExecutor() as executor:
                    # pass self.envs is list of env, without_replacement is list of num
                    for env_updated, obs, act, reward, done in executor.map(
                            worker_unpacker, params):
                        updated_envs.append(env_updated)
                        observations.append(obs)
                        rewards.append(reward)
                        acts.append(act)
                        dones.append(done)

                self.train_envs = updated_envs
            except KeyboardInterrupt:
                print("Caught KeyboardInterrupt, shutting down workers...")
                executor.shutdown(wait=False, cancel_futures=True)
                raise

        else:
            for i, _num in enumerate(without_replacement):
                _, obs, act, reward, done = run_episode_and_get_results(self.train_envs[i], actions[i], terminated[i], _num, self.seed + i)

                observations.append(obs)
                rewards.append(reward)
                acts.append(act)
                dones.append(done)

        return observations, rewards, acts, dones

    def run_val_envs_step(self, actions, terminated):
        observations = []
        rewards = []
        acts = []
        dones = []
        params = []
        updated_envs = []

        for i in range(len(self.val_envs)):
            params.append(
                (self.val_envs[i], actions[i], terminated[i], i,
                 self.seed + i))
        try:
            with ProcessPoolExecutor() as executor:
                # pass self.envs is list of env, without_replacement is list of num
                for env_updated, obs, act, reward, done in executor.map(
                        worker_unpacker, params):
                    updated_envs.append(env_updated)
                    observations.append(obs)
                    rewards.append(reward)
                    acts.append(act)
                    dones.append(done)

                self.val_envs = updated_envs

        except KeyboardInterrupt:
            print("Caught KeyboardInterrupt, shutting down workers...")
            executor.shutdown(wait=False, cancel_futures=True)
            raise

        return observations, rewards, acts, dones

    def learn(self, total_time_steps):
        print(f"Learning... Running {self.max_time_steps_per_episode} time steps per episode, ", end='')
        print(f"{self.train_envs_per_batch} episodes per batch for a total of {total_time_steps} time steps")

        dynamics_model_count = 0
        real_environment_count = 0

        use_true_environment = True

        time_steps_so_far = 0
        episode_rewards = []
        obs = []
        weather_obs = []

        # reset environments
        without_replacement = [i % self.number_of_training_years for i in (range(self.train_envs_per_batch))]
        random.shuffle(without_replacement)
        for i, _num in enumerate(without_replacement):
            state, _ = self.train_envs[i].reset(options={'idx_year':_num})
            ob, weather_df = state
            obs.append(ob)
            weather_obs.append(weather_df)
        dones = [False] * len(obs)
        # Training Loop
        while time_steps_so_far < total_time_steps:
            self.epsilon = linear_schedule(self.start_epsilon, self.end_epsilon,
                                           self.exploration_fraction * total_time_steps, time_steps_so_far)

            if random.random() < self.epsilon:
                actions = np.random.randint(0, len(self.train_envs[0].action_depths), size=len(self.train_envs))
            else:
                q_values = self.q_network(torch.Tensor(obs).to(self.device))
                actions = torch.argmax(q_values, dim=1).cpu().numpy()

            # if self.counter % self.validate_step == 0:
            #     self.validate()

            # rollout from true environment
            if time_steps_so_far > self.start_using_dynamics_model:
                if use_true_environment:
                    if real_environment_count > self.real_env_freq:
                        use_true_environment = False
                        dynamics_model_count = 0
                else:
                    if dynamics_model_count > self.dynamic_env_freq:
                        use_true_environment = True
                        real_environment_count = 0

            if use_true_environment:
                if real_environment_count == 0:
                    obs = []
                    weather_obs = []

                    # reset environments
                    without_replacement = [i % self.number_of_training_years for i in
                                           (range(self.train_envs_per_batch))]
                    random.shuffle(without_replacement)
                    for i, _num in enumerate(without_replacement):
                        state, _ = self.train_envs[i].reset(options={'idx_year': _num})
                        ob, weather_df = state
                        obs.append(ob)
                        weather_obs.append(weather_df)
                    dones = [False] * len(obs)
                (next_state, rewards, acts, next_dones) = self.run_envs_step(actions, dones)
                next_obs = [x[0] for x in next_state]
                next_weather_obs = [x[1] for x in next_state]

                for i, done in enumerate(next_dones):
                    if done:
                        episode_rewards.append(rewards[i])

                if len(episode_rewards) > 20:
                    episode_rewards = episode_rewards[-20:]

                for i in range(len(next_obs)):
                    if not dones[i]:
                        self.rb.add(obs[i], acts[i], rewards[i], next_obs[i], next_dones[i])
                        self.train_buffer.add_with_extern(obs[i], weather_obs[i], acts[i], rewards[i], next_obs[i], next_dones[i])

                obs = next_obs
                dones = next_dones
                weather_obs = next_weather_obs
                real_environment_count += len(obs)
            else:
                # rollout using dynamics model
                if dynamics_model_count == 0:
                    train_dynamics_model(self.model, self.train_buffer, best_model_path=f'{self.seed}_mbrl_model.path')

                    obs = []
                    weather_obs = []

                    # reset environments
                    without_replacement = [i % self.number_of_training_years for i in
                                           (range(self.train_envs_per_batch))]
                    random.shuffle(without_replacement)
                    for i, _num in enumerate(without_replacement):
                        state, _ = self.train_envs[i].reset(options={'idx_year': _num})
                        ob, weather_df = state
                        obs.append(ob)
                        weather_obs.append(weather_df)

                    dones = [False] * len(obs)
                    daps = [1]*len(obs)
                (next_obs, rewards, acts, next_dones, daps) = self.run_dynamic_envs_step(obs, actions, dones, daps)

                if len(episode_rewards) > 20:
                    episode_rewards = episode_rewards[-20:]

                for i in range(len(next_obs)):
                    if not dones[i] and acts[i] is not None:
                        self.rb.add(obs[i], acts[i], rewards[i], next_obs[i], next_dones[i])

                obs = next_obs
                dones = next_dones
                daps = [_dap + self.train_envs[0].days_to_irr for _dap in daps]
                dynamics_model_count += len(obs)

            if time_steps_so_far > self.start_time_steps:
                if time_steps_so_far % self.train_frequency == 0:
                    data = self.rb.sample(self.batch_size)
                    with torch.no_grad():
                        target_max, _ = self.target_network(data['next_state']).max(dim=1)
                        td_target = data['reward'] + self.gamma * target_max * (1 - data['done'].float())

                    old_val = self.q_network(data['state']).gather(1, data['action'].unsqueeze(1)).squeeze()
                    loss = torch.nn.MSELoss()(td_target, old_val)

                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                    self.logger['time_steps_so_far'] = time_steps_so_far
                    self.logger['td_loss_val'] = loss.item()
                    self.logger['q_values'] = old_val.mean().item()
                    self.logger['episode_rewards'] = episode_rewards

                    self.counter += 1
                    self._log_summary()

                if time_steps_so_far % self.target_network_frequency == 0:
                    for target_params, q_params in zip(self.target_network.parameters(), self.q_network.parameters()):
                        target_params.data.copy_(
                            self.tau * q_params.data + (1.0 - self.tau) * target_params.data
                        )

                if time_steps_so_far % self.save_freq == 0:
                    if self.use_richards:
                        torch.save(self.q_network.state_dict(), f'./{self.seed}_richards_mbdqn.pth')
                    else:
                        torch.save(self.q_network.state_dict(), f'./{self.seed}_mbdqn.pth')

            time_steps_so_far += len(obs)

        self.run_evaluation()

    def _init_hyperparameters(self, hyperparameters):
        self.train_envs_per_batch = 1
        self.max_time_steps_per_episode = 30
        self.n_updates_per_iteration = 10
        self.lr = 0.005
        self.gamma = 0.95
        self.clip = 0.2

        self.seed = 45
        self.save_freq = 10

        for param, val in hyperparameters.items():
            exec('self.' + param + ' = ' + str(val))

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
        i_so_far = self.logger['iterations_so_far']
        avg_ep_rewards = np.mean(self.logger['episode_rewards'])
        max_reward = np.max(self.logger['episode_rewards'])
        td_val_loss = self.logger['td_loss_val']
        q_values = self.logger['q_values']
        avg_validation_reward = self.logger['validation_reward']

        # Round decimal places for more aesthetic logging messages
        avg_ep_rewards = str(round(avg_ep_rewards, 2))
        max_reward = str(round(max_reward, 2))
        td_val_loss = str(round(td_val_loss, 5))
        q_values = str(round(q_values, 5))

        if self.use_richards:
            log_file = open(f"{self.seed}_richards_mbdqn_training_log.txt", "a")
        else:
            log_file = open(f"{self.seed}_mbdqn_training_log.txt", "a")

        # Print logging statements
        print(file=log_file, flush=True)
        print(f"-------------------- Iteration #{self.counter} --------------------", file=log_file, flush=True)
        print(f"Average Episodic Return: {avg_ep_rewards}", file=log_file, flush=True)
        print(f"Average Validation Return: {avg_validation_reward}", file=log_file, flush=True)
        print(f"Maximum Episodic Return: {max_reward}", file=log_file, flush=True)
        print(f"Td value loss: {td_val_loss}", file=log_file, flush=True)
        print(f"Q values: {q_values}", file=log_file, flush=True)
        print(f"Time steps So Far: {t_so_far}", file=log_file, flush=True)
        print(f"Iteration took: {delta_t} secs", file=log_file, flush=True)
        print(f"------------------------------------------------------", file=log_file, flush=True)
        print(file=log_file, flush=True)

        # Reset batch-specific logging data
        self.logger['episode_rewards'] = []
