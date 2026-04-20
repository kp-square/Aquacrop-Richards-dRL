import gymnasium as gym
import time
import numpy as np
from torch.optim import AdamW
import torch
import random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from datetime import datetime, timedelta
import json
from torch.optim.lr_scheduler import ExponentialLR
import optuna
from collections import deque
from .buffer import ReplayBuffer
import sys

ctx = get_context('spawn')
import multiprocessing as mp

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
                if action_type == 'Box':
                    action, _ = actor.sample(obs_tensor, deterministic=True)
                    action = action.squeeze(0).numpy()
                else:
                    action, _ = actor.sample(obs_tensor, deterministic=True)
                    action = action.item()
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


def val_worker_unpacker(params):
    seed = params[-1]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return validate_results(*params)


def env_worker(env_id, td_step, gamma, env, cmd_q, res_q):
    obs, _ = env.reset()

    state_queue = deque(maxlen=td_step+1)
    action_queue = deque(maxlen=td_step)
    reward_queue = deque(maxlen=td_step)
    is_expert_queue = deque(maxlen=td_step)
    dones_queue = deque(maxlen=td_step)
    while True:
        cmd, data, is_expert, reset_id = cmd_q.get()

        if cmd == "step":
            transitions_to_send = []
            action = data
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
                    is_expert_queue[0]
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
                        is_expert_queue[k]
                    ))
                state_queue.clear()
                action_queue.clear()
                reward_queue.clear()
                dones_queue.clear()
                is_expert_queue.clear()

            obs = env.reset(options={'idx_year': reset_id})[0] if done else next_obs
            res_q.put({'transitions': transitions_to_send, 'observation': obs})

        elif cmd == "reset":
            obs, _ = env.reset(options={'idx_year': reset_id})
            state_queue.clear()
            action_queue.clear()
            reward_queue.clear()
            dones_queue.clear()
            is_expert_queue.clear()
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


class SAC:
    """Soft Actor-Critic algorithm implementation."""

    def __init__(self, actor_class, critic_class, train_envs, test_envs, **hyperparameters):
        assert (type(train_envs[0].observation_space) is gym.spaces.Box)
        assert (type(train_envs[0].action_space) is gym.spaces.Box or
                type(train_envs[0].action_space) is gym.spaces.Discrete)

        self.parallel = False
        self.use_richards = False
        self.batch_size = 256
        self.buffer_size = 100000
        self.learning_starts = 1000
        self.tau = 0.005  # Target network update rate
        self.gamma = 0.99
        self.lr = 3e-4
        self.critic_lr = 3e-4
        self.alpha = 0.05  # Entropy coefficient (can be auto-tuned)
        self.auto_entropy_tuning = True
        self.updates_per_step = 1
        self.number_of_training_years = 16
        self.val_envs_n = 4
        self.total_years = 20
        self.log_results = True
        self.train_envs_per_batch = 16
        self.model_type = 'sac'
        self.finetune = False
        self.seed = 42
        self.days_to_irr = 7
        self.n_step_td = 1
        self.ga_policy = []
        self.use_bc = False
        self.expert_actions_controller = 0.9999
        self.expert_actions_prob_init = 0.5
        self.bc_weight = 0.1
        self.entropy_weight = 0.78
        self.sirp_id = 136
        self.treatment_id = 6
        self.mode = 'train'

        self._init_hyperparameters(hyperparameters)

        if self.ga_policy:
            self.use_bc = True

        self.val_years = self.total_years - self.number_of_training_years
        self.train_envs = train_envs
        self.test_envs = test_envs
        self.episode_length = 164 // self.days_to_irr

        if self.use_richards:
            self.model_type += '_richards'
        if self.finetune:
            self.model_type += '_ft'
        if self.use_bc:
            self.model_type += '_bc'

        self.action_dim = 0
        action_type = ''

        self.obs_dim = train_envs[0].observation_space.shape[0]
        if type(train_envs[0].action_space) is gym.spaces.Box:
            self.action_dim = train_envs[0].action_space.shape[0]
            self.discrete = False
        else:
            self.action_dim = train_envs[0].action_space.n
            self.discrete = True

        self.action_space_type = 'Discrete' if self.discrete else 'Box'

        if self.action_dim == 0:
            action_type = 'cont'
        elif self.action_dim == 2:
            action_type = 'bin'
        else:
            action_type = 'desc'

        self.actor_model_path = f'./sac_exp/{self.seed}_d{self.days_to_irr}_n{self.n_step_td}_{self.model_type}_{action_type}_{self.sirp_id}_{self.treatment_id}_actor.pth'
        self.critic_model_path = f'./sac_exp/{self.seed}_d{self.days_to_irr}_n{self.n_step_td}_{self.model_type}_{action_type}_{self.sirp_id}_{self.treatment_id}_critic.pth'
        self.log_file_path = f'./sac_exp/{self.seed}_d{self.days_to_irr}_n{self.n_step_td}_{self.model_type}_{action_type}_{self.sirp_id}_{self.treatment_id}_training_log.txt'
        self.result_file_path = f'./sac_exp/{self.seed}_d{self.days_to_irr}_n{self.n_step_td}_{self.model_type}_{action_type}_{self.sirp_id}_{self.treatment_id}_test_results.json'

        # Initialize networks
        self.actor = actor_class(self.obs_dim, self.action_dim)
        self.critic = critic_class(self.obs_dim, self.action_dim)
        self.critic_target = critic_class(self.obs_dim, self.action_dim)

        # Copy critic weights to target
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Optimizers
        self.actor_optim = AdamW(self.actor.parameters(), lr=self.lr, weight_decay=0.001)
        self.critic_optim = AdamW(self.critic.parameters(), lr=self.critic_lr, weight_decay=0.001)

        self.scheduler_actor = ExponentialLR(self.actor_optim, gamma=0.9995)
        self.scheduler_critic = ExponentialLR(self.critic_optim, gamma=0.9995)

        if self.mode == 'train':
            with open(self.log_file_path, 'w') as f:
                f.write(str(hyperparameters))

        # Automatic entropy tuning
        if self.auto_entropy_tuning:
            if self.discrete:
                # For discrete, target entropy is -log(1/|A|) * ratio
                self.target_entropy = - self.entropy_weight * np.log(1.0 / self.action_dim)
            else:
                # For continuous, target entropy is -dim(A)
                self.target_entropy = -self.action_dim
            self.log_alpha = torch.zeros(1, requires_grad=True)
            self.alpha = self.log_alpha.exp().item()
            self.alpha_optim = AdamW([self.log_alpha], lr=self.lr, weight_decay=0.01)

        # Replay buffer
        # self.replay_buffer = ReplayBuffer(
        #     self.buffer_size, self.obs_dim, self.action_dim, self.discrete
        # )

        self.replay_buffer = ReplayBuffer(self.buffer_size, (self.obs_dim,), device='cpu')

        self.counter = 0

        self.logger = {
            'delta_t': time.time_ns(),
            'time_steps_so_far': 0,
            'iterations_so_far': 0,
            'episode_rewards': [],
            'actor_losses': [],
            'critic_losses': [],
            'alpha_losses': [],
            'validation_reward': 0.0,
            'Entropy': 0.0,
            'Target Entropy': 0.0
        }

    
    def select_action(self, obs, deterministic=False):
        """Select action from the policy. obs can be a single observation or a list/batch."""
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs)
            # If single observation (1-D), add batch dim; otherwise keep as batch
            single = obs_tensor.ndim == 1
            if single:
                obs_tensor = obs_tensor.unsqueeze(0)
            if self.discrete:
                action, log_prob, probs, entropy = self.actor.sample(obs_tensor, deterministic)
                if single:
                    return action.squeeze(0), log_prob.squeeze(0)
                return action, log_prob
            else:
                action, log_prob = self.actor.sample(obs_tensor, deterministic)
                if single:
                    return action.squeeze(0).numpy(), log_prob.item()
                return action.numpy(), log_prob.squeeze(-1).numpy()

    
    def update(self):
        """Perform one gradient update step."""
        if len(self.replay_buffer) < self.learning_starts:
            return None, None, None

        # Sample from replay buffer
        obs, actions, rewards, next_obs, dones, expert_acts = self.replay_buffer.sample(self.batch_size)
        dones = dones.float()
        # Update critic
        with torch.no_grad():
            if self.discrete:
                # For discrete SAC
                next_probs = torch.softmax(self.actor(next_obs), dim=-1)
                next_log_probs = torch.log(next_probs + 1e-8)
                next_q1, next_q2 = self.critic_target(next_obs)
                next_q = torch.min(next_q1, next_q2)
                # V(s') = sum_a pi(a|s') * (Q(s', a) - alpha * log pi(a|s'))
                next_v = (next_probs * (next_q - self.alpha * next_log_probs)).sum(-1)
                target_q = rewards + self.gamma ** self.n_step_td * (1 - dones) * next_v
            else:
                # For continuous SAC
                next_action, next_log_prob = self.actor.sample(next_obs)
                next_q1, next_q2 = self.critic_target(next_obs, next_action)
                next_q = torch.min(next_q1, next_q2).squeeze(-1)
                target_q = rewards + self.gamma ** self.n_step_td * (1 - dones) * (next_q - self.alpha * next_log_prob.squeeze(-1))

        if self.discrete:
            current_q1, current_q2 = self.critic(obs)
            current_q1 = current_q1.gather(1, actions.unsqueeze(-1)).squeeze(-1)
            current_q2 = current_q2.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        else:
            current_q1, current_q2 = self.critic(obs, actions)
            current_q1 = current_q1.squeeze(-1)
            current_q2 = current_q2.squeeze(-1)

        critic_loss = torch.nn.MSELoss()(current_q1, target_q) + torch.nn.MSELoss()(current_q2, target_q)

        self.critic_optim.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        self.critic_optim.step()

        # Update actor
        if self.discrete:
            logits = self.actor(obs)
            probs = torch.softmax(logits, dim=-1)
            log_probs = torch.log(probs + 1e-8)
            q1, q2 = self.critic(obs)
            q = torch.min(q1, q2)
            # Actor loss: E[alpha * log pi - Q]
            actor_loss = (probs * (self.alpha * log_probs - q)).sum(-1).mean()
            entropy = -(probs * log_probs).sum(-1).mean()

            bc_loss = torch.tensor(0.0, device=obs.device)

            if self.use_bc:
                expert_actions = get_ga_actions(self.ga_policy, obs, self.action_dim, self.action_space_type, self.days_to_irr)
                expert_actions = torch.as_tensor(
                    expert_actions, device=obs.device, dtype=torch.long
                )

                # Option 2 (better): only apply BC on expert-generated transitions
                # if batch contains a boolean mask `is_expert`
                mask = expert_acts.bool()
                if mask.any():
                    bc_loss = torch.nn.functional.cross_entropy(logits[mask], expert_actions[mask])

            # Final actor loss
            actor_loss = actor_loss + self.bc_weight * bc_loss
        else:
            action_new, log_prob_new = self.actor.sample(obs)
            q1_new, q2_new = self.critic(obs, action_new)
            q_new = torch.min(q1_new, q2_new)
            actor_loss = (self.alpha * log_prob_new - q_new).mean()
            entropy = -log_prob_new.mean()

        self.actor_optim.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.actor_optim.step()

        # Update alpha (entropy coefficient)
        alpha_loss = None
        if self.auto_entropy_tuning:
            if self.discrete:
                # Increase alpha when policy entropy is below target, decrease when above.
                alpha_loss = -(self.log_alpha.exp() * (self.target_entropy - entropy).detach()).mean()
            else:
                alpha_loss = -(self.log_alpha.exp() * (log_prob_new + self.target_entropy).detach()).mean()

            self.alpha_optim.zero_grad()
            alpha_loss.backward()
            self.alpha_optim.step()
            self.alpha = self.log_alpha.exp().item()
        self.logger['Entropy'] = entropy
        self.logger['Target Entropy'] = self.target_entropy
        # Soft update target network
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return critic_loss.item(), actor_loss.item(), alpha_loss.item() if alpha_loss is not None else 0.0

    
    def run_envs_step(self, actions, cum_rewards, terminated):
        without_replacement = [i % self.number_of_training_years for i in range(max(self.number_of_training_years, self.train_envs_per_batch))]
        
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


    def validate(self, log_results=False, allyears=False):
        """Run validation episodes."""
        self.actor.eval()
        without_replacement = [self.number_of_training_years + (i % self.val_years) for i in range(self.val_envs_n)]
        if allyears:
            without_replacement = [i for i in range(self.number_of_training_years + self.val_years)]

        val_rewards = []
        test_results = {}

        if self.parallel and not sys.platform.startswith('win'):
            params = []
            for i, _num in enumerate(without_replacement):
                params.append((self.test_envs[i], self.actor, _num, self.seed + i))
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
                    self.test_envs[i], self.actor, _num, self.seed + i
                )
                val_rewards.append(reward)
                test_results[simcalyear] = {'irr': irr_results, 'reward': reward}

        if log_results:
            with open(self.result_file_path, 'w') as f:
                json.dump(test_results, f, indent=2)

        self.logger['validation_reward'] = sum(val_rewards) / max(1, len(val_rewards))
        self.actor.train()


    def learn(self, total_time_steps, trial=None):

        print(f"{self.train_envs_per_batch} episodes per batch for a total of {total_time_steps} time steps")

        time_steps_so_far = 0
        episode_rewards = deque(maxlen=48)
        obs = []

        self.validate()

        best_validation_reward = -float('inf')
        episode_count = 0

        # For behavioral cloning
        expert_actions_prob = self.expert_actions_prob_init

        names = [f"env_{i + 1}" for i in range(len(self.train_envs))]
        processes, procs = setup_workers(self.train_envs, names, self.n_step_td, self.gamma)

        # reset environments
        without_replacement = [i % self.number_of_training_years for i in (range(self.train_envs_per_batch))]
        random.shuffle(without_replacement)

        for (_, cmd_q, _), reset_id in zip(processes, without_replacement):
            cmd_q.put(("reset", 0, False, reset_id))

        transitions = [res_q.get() for _, _, res_q in processes]
        for transition, name in zip(transitions, names):
            obs.append(transition)

        # Training Loop
        while time_steps_so_far < total_time_steps:
            if len(self.replay_buffer) < self.learning_starts:
                # Random action during initial exploration
                if self.discrete:
                    actions = [self.train_envs[i].action_space.sample() for i in range(len(self.train_envs))]
                    is_expert_action = [False] * len(self.train_envs)
                else:
                    actions = [np.random.uniform(0, 1, size=self.action_dim) for i in range(len(self.train_envs))]
                    is_expert_action = [False] * len(obs)
                log_prob = 0
            else:
                if self.use_bc and expert_actions_prob > random.random():
                    actions = get_ga_actions(self.ga_policy, obs, self.action_dim, self.action_space_type, self.days_to_irr).cpu().numpy()
                    is_expert_action = [True] * len(obs)
                else:
                    actions, log_prob = self.select_action(obs)
                    is_expert_action = [False] * len(obs)

            # if self.counter % self.validate_step == 0:
            #     self.validate()

            for (_, cmd_q, _), action, is_expert_flag, reset_id in zip(processes, actions, is_expert_action, without_replacement):
                cmd_q.put(("step", action, is_expert_flag, reset_id))
            obs = []
            for _, _, res_q in processes:
                obj = res_q.get()
                batch = obj['transitions']
                ob = obj['observation']
                obs.append(ob)
                added_reward = False
                for transition in batch:
                    self.replay_buffer.add(state=transition[0], action=transition[1], reward=transition[2],
                                next_state=transition[3], done=transition[4], is_expert=transition[5])
                    if not added_reward and transition[4]:
                        added_reward = True
                        episode_rewards.append(transition[2])
                        episode_count += 1

            if time_steps_so_far % self.episode_length == 0:
                random.shuffle(without_replacement)

            if len(self.replay_buffer) > self.learning_starts:
                for _ in range(self.updates_per_step):
                    critic_loss, actor_loss, alpha_loss = self.update()
                    if critic_loss is not None:
                        self.logger['critic_losses'].append(critic_loss)
                        self.logger['actor_losses'].append(actor_loss)
                        self.logger['alpha_losses'].append(alpha_loss)

                self.logger['time_steps_so_far'] = time_steps_so_far
                self.logger['episode_rewards'] = list(episode_rewards.copy())

                self.counter += 1
                self.logger['iterations_so_far'] = self.counter

                if self.counter % 200 == 0:
                    self.scheduler_actor.step()
                    self.scheduler_critic.step()

                expert_actions_prob = self.expert_actions_prob_init * self.expert_actions_controller ** self.counter

                # Validation and logging
                if self.log_results and self.counter % self.episode_length == 0:
                    self._log_summary()
                    self.logger['actor_losses'] = []
                    self.logger['critic_losses'] = []
                    self.logger['alpha_losses'] = []

                if self.counter % (5 * self.episode_length) == 0:
                    self.validate()
                    if self.logger['validation_reward'] > best_validation_reward:
                        best_validation_reward = self.logger['validation_reward']
                        torch.save(self.actor.state_dict(), self.actor_model_path)
                        torch.save(self.critic.state_dict(), self.critic_model_path)

            time_steps_so_far += len(obs)
        if self.log_results:
            self.actor.load_state_dict(torch.load(self.actor_model_path))
            self.validate(log_results=True)

        for (_, cmd_q, _), reset_id in zip(processes, without_replacement):
            cmd_q.put(("exit", 0, False, reset_id))

        for p in procs:
            p.join()

        return np.mean(episode_rewards)

    def _init_hyperparameters(self, hyperparameters):
        self.max_time_steps_per_episode = 200

        for param, val in hyperparameters.items():
            setattr(self, param, val)

        if self.seed is not None:
            assert type(self.seed) is int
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
        """Log training progress."""
        delta_t = self.logger['delta_t']
        self.logger['delta_t'] = time.time_ns()
        delta_t = (self.logger['delta_t'] - delta_t) / 1e9

        t_so_far = self.logger['time_steps_so_far']
        i_so_far = self.logger['iterations_so_far']
        avg_ep_rewards = np.mean(self.logger['episode_rewards']) if self.logger['episode_rewards'] else 0
        avg_actor_loss = np.mean(self.logger['actor_losses']) if self.logger['actor_losses'] else 0
        avg_critic_loss = np.mean(self.logger['critic_losses']) if self.logger['critic_losses'] else 0
        avg_alpha_loss = np.mean(self.logger['alpha_losses']) if self.logger['alpha_losses'] else 0
        avg_validation_reward = self.logger['validation_reward']

        entropy = self.logger['Entropy']
        t_entropy = self.logger['Target Entropy']
        
        # de-normalize
        avg_ep_rewards = avg_ep_rewards * 100
        avg_validation_reward = avg_validation_reward * 100

        log_file = open(self.log_file_path, "a")

        print(file=log_file, flush=True)
        print(f"-------------------- Iteration #{i_so_far} --------------------", file=log_file, flush=True)
        print(f"Average Episodic Return: {avg_ep_rewards:.2f}", file=log_file, flush=True)
        print(f"Average Validation Return: {avg_validation_reward:.2f}", file=log_file, flush=True)
        print(f"Average Actor Loss: {avg_actor_loss:.5f}", file=log_file, flush=True)
        print(f"Average Critic Loss: {avg_critic_loss:.5f}", file=log_file, flush=True)
        print(f"Average Alpha Loss: {avg_alpha_loss:.5f}", file=log_file, flush=True)
        print(f"Current Alpha: {self.alpha:.4f}", file=log_file, flush=True)
        print(f"Entropy: {entropy:.4f}", file=log_file, flush=True)
        print(f"Target Entropy: {t_entropy:.4f}", file=log_file, flush=True)
        print(f"Buffer Size: {len(self.replay_buffer)}", file=log_file, flush=True)
        print(f"Time steps So Far: {t_so_far}", file=log_file, flush=True)
        print(f"Iteration took: {delta_t:.2f} secs", file=log_file, flush=True)
        print(f"------------------------------------------------------", file=log_file, flush=True)
        print(file=log_file, flush=True)
        log_file.close()
