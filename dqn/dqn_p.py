import gymnasium as gym
import sys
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
import multiprocessing as mp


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


def env_worker(env_id, td_step, gamma, env, cmd_q, res_q):
    obs, _ = env.reset()

    state_queue = deque(maxlen=td_step+1)
    action_queue = deque(maxlen=td_step)
    is_expert_queue = deque(maxlen=td_step)
    reward_queue = deque(maxlen=td_step)
    dones_queue = deque(maxlen=td_step)
    while True:
        cmd, data, reset_id = cmd_q.get()

        if cmd == "step":
            transitions_to_send = []
            if isinstance(data, tuple):
                action, is_expert = data
            else:
                action, is_expert = data, False
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if len(state_queue) == 0:
                state_queue.append(obs)
            action_queue.append(action)
            is_expert_queue.append(is_expert)
            reward_queue.append(reward)
            dones_queue.append(done)
            state_queue.append(next_obs)

            already_sent = False

            if len(state_queue) == td_step + 1:
                G = sum(gamma ** j * reward_queue[j] for j in range(td_step))
                transitions_to_send.append((
                    state_queue[0],
                    action_queue[0],
                    G,
                    state_queue[-1],
                    dones_queue[-1],
                    is_expert_queue[0],
                ))
                already_sent = True
            if done:
                start = 1 if already_sent else 0
                for k in range(start, len(dones_queue)):
                    remaining_steps = len(dones_queue) - k
                    G = sum(gamma ** j * reward_queue[k + j] for j in range(remaining_steps))
                    transitions_to_send.append((
                        state_queue[k],
                        action_queue[k],
                        G,
                        state_queue[-1],
                        True,
                        is_expert_queue[k],
                    ))
                state_queue.clear()
                action_queue.clear()
                is_expert_queue.clear()
                reward_queue.clear()
                dones_queue.clear()
            
            obs = env.reset(options={'idx_year': reset_id})[0] if done else next_obs
            res_q.put({'transitions': transitions_to_send, 'observation': obs})

        elif cmd == "reset":
            obs, _ = env.reset(options={'idx_year': reset_id})
            state_queue.clear()
            action_queue.clear()
            is_expert_queue.clear()
            reward_queue.clear()
            dones_queue.clear()
            res_q.put(obs)

        elif cmd == "exit":
            break


def setup_workers(envs, names, td_step, gamma):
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
            args=(name, td_step, gamma, envs[i], cmd_q, res_q),
            name=name,
            daemon=True,
        )

        p.start()
        processes.append((name, cmd_q, res_q))
        procs.append(p)

    return processes, procs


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
        self.ga_policy = []
        self.use_bc = False
        self.margin_delta = 0.8
        self.lambda_bc = 1.0
        self.expert_actions_controller = 0.9999
        self.expert_actions_prob_init = 0.5
        self.use_bc_loss = True
        self.finetune = False
        self._init_hyperparameters(hyperparameters)

        if self.ga_policy:
            self.use_bc = True

        self.val_years = self.total_years - self.number_of_training_years

        self.train_envs = train_envs
        self.test_envs = test_envs
        self.episode_length = 164 // self.days_to_irr

        self.obs_dim = train_envs[0].observation_space.shape[0]

        if self.use_richards:
            self.model_type += '_richards'

        if self.finetune:
            self.model_type += '_ft'

        if self.use_bc:
            self.model_type += '_bc'

        self.action_dim = 0
        action_type = ''
        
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

        self.model_path = f'./dqn_exp/{self.seed}_d{self.days_to_irr}_n{self.n_step_td}_{self.model_type}_{action_type}.pth'
        self.log_path = f"./dqn_exp/{self.seed}_d{self.days_to_irr}_n{self.n_step_td}_{self.model_type}_{action_type}_training_log.txt"
        self.result_file_path = f'./dqn_exp/{self.seed}_d{self.days_to_irr}_n{self.n_step_td}_{self.model_type}_{action_type}_test_results.json'

        with open(self.log_path, 'w') as f:
            f.write(str(hyperparameters))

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


    def validate(self, log_results=False, allyears=False):
        """Run validation episodes."""
        self.q_network.eval()
        without_replacement = [self.number_of_training_years + (i % self.val_years) for i in range(self.val_envs_n)]
        if allyears:
            without_replacement = [i for i in range(self.number_of_training_years + self.val_years)]

        val_rewards = []
        test_results = {}

        if self.parallel and not sys.platform.startswith("win"):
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
            with open(self.result_file_path, 'w') as f:
                json.dump(test_results, f, indent=2)

        self.logger['validation_reward'] = sum(val_rewards) / max(1, len(val_rewards))
        self.q_network.train()


    def learn(self, total_time_steps):
        print(f"{self.train_envs_per_batch} episodes per batch for a total of {total_time_steps} time steps")

        time_steps_so_far = 0
        episode_rewards = deque(maxlen=48)
        obs = []

        expert_actions_prob = self.expert_actions_prob_init

        self.validate()
        best_val_reward= -float('inf')
        
        names = [f"env_{i+1}" for i in range(len(self.train_envs))]
        processes, procs = setup_workers(self.train_envs, names, self.n_step_td, self.gamma)

        # reset environments
        without_replacement = [i % self.number_of_training_years for i in range(max(self.number_of_training_years, self.train_envs_per_batch))]
        random.shuffle(without_replacement)

        for (_, cmd_q, _), reset_id in zip(processes, without_replacement):
            cmd_q.put(("reset", 0, reset_id))

        transitions = [res_q.get() for _, _, res_q in processes]
        for transition, name in zip(transitions, names):
            obs.append(transition)

        # Training Loop
        while time_steps_so_far < total_time_steps:
            self.epsilon = linear_schedule(self.start_epsilon, self.end_epsilon,
                                           self.exploration_fraction * total_time_steps, time_steps_so_far)

            if random.random() < self.epsilon:
                actions = np.random.randint(0, self.action_dim, size=len(obs))
                is_expert_action = [False] * len(obs)
            else:
                if self.use_bc and expert_actions_prob > random.random():
                    actions = get_ga_actions(self.ga_policy, obs, self.action_dim, self.action_space_type, self.days_to_irr).cpu().numpy()
                    is_expert_action = [True] * len(obs)
                else:
                    q_values = self.q_network(torch.Tensor(obs).to(self.device))
                    actions = torch.argmax(q_values, dim=1).cpu().numpy()
                    is_expert_action = [False] * len(obs)

            # if self.counter % self.validate_step == 0:
            #     self.validate()

            for (_, cmd_q, _), action, exp_flag, reset_id in zip(processes, actions, is_expert_action, without_replacement):
                cmd_q.put(("step", (action, exp_flag), reset_id))
            obs = []
            for _, _, res_q in processes:
                obj = res_q.get()
                batch = obj['transitions']
                ob = obj['observation']
                obs.append(ob)
                added_reward = False
                for transition in batch:
                    self.rb.add(state=transition[0], action=transition[1], reward=transition[2],
                                next_state=transition[3], done=transition[4],
                                is_expert=transition[5] if self.use_bc else False)
                    if not added_reward and transition[4]:
                        added_reward = True
                        episode_rewards.append(transition[2])

            if time_steps_so_far % (len(self.train_envs) * self.episode_length) == 0:
                random.shuffle(without_replacement)

            if time_steps_so_far > self.start_time_steps and len(self.rb) > 0:
                if self.counter % 1 == 0:
                    data = self.rb.sample(
                        batch_size=self.batch_size
                    )
                    with torch.no_grad():
                        best_actions = self.q_network(data['next_state']).argmax(dim=1)
                        q_values_from_target = self.target_network(data['next_state'])
                        target_q = q_values_from_target.gather(1, best_actions.unsqueeze(1)).squeeze()
                        td_target = data['reward'] + (self.gamma ** self.n_step_td) * target_q * (1 - data['done'].float())

                    q_all = self.q_network(data['state'])
                    old_val = q_all.gather(1, data['action'].unsqueeze(1)).squeeze()
                    #td_loss = torch.nn.MSELoss()(old_val, td_target)
                    td_loss = torch.nn.HuberLoss(delta=1.0)(old_val, td_target)
                    loss = td_loss
                    if self.use_bc and self.use_bc_loss:
                        is_expert = data['is_expert']
                        if is_expert.any():
                            q_exp = q_all[is_expert]
                            a_exp = data['action'][is_expert]
                            q_expert = q_exp.gather(1, a_exp.unsqueeze(1)).squeeze(1)
                            margin = torch.full_like(q_exp, self.margin_delta)
                            margin.scatter_(1, a_exp.unsqueeze(1), 0.0)
                            max_other = (q_exp + margin).max(dim=1).values
                            bc_loss = (max_other - q_expert).mean()
                            loss = td_loss + self.lambda_bc * bc_loss

                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    if self.counter % 200 == 0:
                        self.scheduler.step()

                    self.logger['time_steps_so_far'] = time_steps_so_far
                    self.logger['td_loss_val'] = loss.item()
                    self.logger['q_values'] = old_val.mean().item()
                    self.logger['episode_rewards'] = list(episode_rewards.copy())
                    self.logger['epsilon'] = self.epsilon

                self.counter += 1
                expert_actions_prob = self.expert_actions_prob_init * self.expert_actions_controller ** self.counter
                if self.log_results and self.counter % self.episode_length == 0:
                    self._log_summary()

                for target_params, q_params in zip(self.target_network.parameters(), self.q_network.parameters()):
                    target_params.data.copy_(
                        self.tau * q_params.data + (1.0 - self.tau) * target_params.data
                    )

                if self.counter % (5 * self.episode_length) == 0:
                    self.validate()

                    if self.log_results and self.logger['validation_reward'] > best_val_reward:
                        best_val_reward = self.logger['validation_reward']
                        torch.save(self.q_network.state_dict(), self.model_path)

            time_steps_so_far += len(self.train_envs)

        if self.log_results:
            self.q_network.load_state_dict(torch.load(self.model_path))
            self.validate(log_results=True)

        for (_, cmd_q, _), reset_id in zip(processes, without_replacement):
            cmd_q.put(("exit", 0, reset_id))

        for p in procs:
            p.join()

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
