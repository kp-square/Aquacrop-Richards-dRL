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
import optuna
from collections import deque

ctx = get_context('spawn')


class ReplayBuffer:
    """Experience replay buffer for off-policy learning."""
    def __init__(self, capacity, obs_dim, action_dim, discrete=False):
        self.capacity = capacity
        self.discrete = discrete
        self.ptr = 0
        self.size = 0

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        if discrete:
            self.actions = np.zeros((capacity,), dtype=np.int64)
        else:
            self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)

    def add(self, obs, action, reward, next_obs, done):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idxs = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.obs[idxs]),
            torch.LongTensor(self.actions[idxs]) if self.discrete else torch.FloatTensor(self.actions[idxs]),
            torch.FloatTensor(self.rewards[idxs]),
            torch.FloatTensor(self.next_obs[idxs]),
            torch.FloatTensor(self.dones[idxs])
        )

    def __len__(self):
        return self.size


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


def val_worker_unpacker(params):
    seed = params[-1]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return validate_results(*params)


class SAC:
    """Soft Actor-Critic algorithm implementation."""

    def __init__(self, actor_class, critic_class, train_envs, **hyperparameters):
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

        self._init_hyperparameters(hyperparameters)

        self.val_years = self.total_years - self.number_of_training_years
        self.train_envs = train_envs

        if self.use_richards:
            self.model_type += '_richards'
        if self.finetune:
            self.model_type += '_ft'

        self.actor_model_path = f'./{self.seed}_d{self.days_to_irr}_{self.model_type}_actor.pth'
        self.critic_model_path = f'./{self.seed}_d{self.days_to_irr}_{self.model_type}_critic.pth'

        self.obs_dim = train_envs[0].observation_space.shape[0]
        if type(train_envs[0].action_space) is gym.spaces.Box:
            self.action_dim = train_envs[0].action_space.shape[0]
            self.discrete = False
        else:
            self.action_dim = train_envs[0].action_space.n
            self.discrete = True

        self.action_space_type = 'Discrete' if self.discrete else 'Box'

        # Initialize networks
        self.actor = actor_class(self.obs_dim, self.action_dim)
        self.critic = critic_class(self.obs_dim, self.action_dim)
        self.critic_target = critic_class(self.obs_dim, self.action_dim)

        # Copy critic weights to target
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Optimizers
        self.actor_optim = AdamW(self.actor.parameters(), lr=self.lr, weight_decay=0.01)
        self.critic_optim = AdamW(self.critic.parameters(), lr=self.critic_lr, weight_decay=0.01)

        # Automatic entropy tuning
        if self.auto_entropy_tuning:
            if self.discrete:
                # For discrete, target entropy is -log(1/|A|) * ratio
                self.target_entropy = -np.log(1.0 / self.action_dim) * 0.98
            else:
                # For continuous, target entropy is -dim(A)
                self.target_entropy = -self.action_dim
            self.log_alpha = torch.zeros(1, requires_grad=True)
            self.alpha = self.log_alpha.exp().item()
            self.alpha_optim = AdamW([self.log_alpha], lr=self.lr, weight_decay=0.01)

        # Replay buffer
        self.replay_buffer = ReplayBuffer(
            self.buffer_size, self.obs_dim, self.action_dim, self.discrete
        )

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
        }

    def select_action(self, obs, deterministic=False):
        """Select action from the policy."""
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            if self.discrete:
                action, log_prob, probs, entropy = self.actor.sample(obs_tensor, deterministic)
                return action.item(), log_prob.item()
            else:
                action, log_prob = self.actor.sample(obs_tensor, deterministic)
                return action.squeeze(0).numpy(), log_prob.item()

    def update(self):
        """Perform one gradient update step."""
        if len(self.replay_buffer) < self.learning_starts:
            return None, None, None

        # Sample from replay buffer
        obs, actions, rewards, next_obs, dones = self.replay_buffer.sample(self.batch_size)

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
                target_q = rewards + (1 - dones) * self.gamma * next_v
            else:
                # For continuous SAC
                next_action, next_log_prob = self.actor.sample(next_obs)
                next_q1, next_q2 = self.critic_target(next_obs, next_action)
                next_q = torch.min(next_q1, next_q2).squeeze(-1)
                target_q = rewards + (1 - dones) * self.gamma * (next_q - self.alpha * next_log_prob.squeeze(-1))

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
            probs = torch.softmax(self.actor(obs), dim=-1)
            log_probs = torch.log(probs + 1e-8)
            q1, q2 = self.critic(obs)
            q = torch.min(q1, q2)
            # Actor loss: E[alpha * log pi - Q]
            actor_loss = (probs * (self.alpha * log_probs - q)).sum(-1).mean()
            entropy = -(probs * log_probs).sum(-1).mean()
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
                alpha_loss = -(self.log_alpha.exp() * (entropy + self.target_entropy).detach()).mean()
            else:
                alpha_loss = -(self.log_alpha.exp() * (log_prob_new + self.target_entropy).detach()).mean()

            self.alpha_optim.zero_grad()
            alpha_loss.backward()
            self.alpha_optim.step()
            self.alpha = self.log_alpha.exp().item()

        # Soft update target network
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return critic_loss.item(), actor_loss.item(), alpha_loss.item() if alpha_loss is not None else 0.0

    def collect_rollout(self, env, env_idx):
        """Collect one episode of experience."""
        obs, _ = env.reset(options={'idx_year': env_idx % self.number_of_training_years}, seed=self.counter + env_idx)
        done = False
        episode_reward = 0
        episode_length = 0

        while not done:
            if len(self.replay_buffer) < self.learning_starts:
                # Random action during initial exploration
                if self.discrete:
                    action = env.action_space.sample()
                else:
                    action = np.random.uniform(0, 1, size=self.action_dim)
                log_prob = 0
            else:
                action, log_prob = self.select_action(obs)

            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            self.replay_buffer.add(obs, action, reward, next_obs, float(done))

            obs = next_obs
            episode_reward += reward
            episode_length += 1

            # Perform updates
            if len(self.replay_buffer) >= self.learning_starts:
                for _ in range(self.updates_per_step):
                    critic_loss, actor_loss, alpha_loss = self.update()
                    if critic_loss is not None:
                        self.logger['critic_losses'].append(critic_loss)
                        self.logger['actor_losses'].append(actor_loss)
                        self.logger['alpha_losses'].append(alpha_loss)

        return episode_reward, episode_length

    def validate(self, log_results=False, allyears=False):
        """Run validation episodes."""
        self.actor.eval()
        without_replacement = [self.number_of_training_years + (i % self.val_years) for i in range(self.val_envs_n)]
        if allyears:
            without_replacement = [i for i in range(self.number_of_training_years + self.val_years)]

        val_rewards = []
        test_results = {}

        if self.parallel:
            params = []
            for i, _num in enumerate(without_replacement):
                params.append((self.train_envs[i], self.actor, _num, self.seed + i))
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
                    self.train_envs[i], self.actor, _num, self.seed + i
                )
                val_rewards.append(reward)
                test_results[simcalyear] = {'irr': irr_results, 'reward': reward}

        if log_results:
            with open(f'{self.seed}_d{self.days_to_irr}_{self.model_type}_test_results.json', 'w') as f:
                json.dump(test_results, f, indent=2)

        self.logger['validation_reward'] = sum(val_rewards) / max(1, len(val_rewards))
        self.actor.train()

    def learn(self, total_time_steps, trial=None):
        """Main training loop."""
        print(f"Learning SAC... Total time steps: {total_time_steps}")
        print(f"Using {len(self.train_envs)} environments, buffer size: {self.buffer_size}")

        all_rewards = []
        time_steps_so_far = 0
        iterations_so_far = 0
        best_validation_reward = float('-inf')

        episode_rewards_window = deque(maxlen=100)

        if self.log_results:
            self.validate(log_results=False)

        while time_steps_so_far < total_time_steps:
            # Collect experience from each environment
            batch_rewards = []
            batch_lengths = []

            for i, env in enumerate(self.train_envs):
                episode_reward, episode_length = self.collect_rollout(env, i + self.counter * len(self.train_envs))
                batch_rewards.append(episode_reward)
                batch_lengths.append(episode_length)
                time_steps_so_far += episode_length

            iterations_so_far += 1
            self.counter += 1

            self.logger['time_steps_so_far'] = time_steps_so_far
            self.logger['iterations_so_far'] = iterations_so_far
            self.logger['episode_rewards'] = batch_rewards

            avg_reward = np.mean(batch_rewards)
            episode_rewards_window.append(avg_reward)
            all_rewards.append(avg_reward)

            # Validation and logging
            if self.log_results and iterations_so_far % 5 == 0:
                self.validate(log_results=False)
                self._log_summary()

                if self.logger['validation_reward'] > best_validation_reward:
                    best_validation_reward = self.logger['validation_reward']
                    torch.save(self.actor.state_dict(), self.actor_model_path)
                    torch.save(self.critic.state_dict(), self.critic_model_path)

            # Optuna pruning
            if trial is not None:
                trial.report(avg_reward, step=time_steps_so_far)
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

            # Reset logger lists
            self.logger['actor_losses'] = []
            self.logger['critic_losses'] = []
            self.logger['alpha_losses'] = []

        if self.log_results:
            self.actor.load_state_dict(torch.load(self.actor_model_path))
            self.validate(log_results=True)

        return np.mean(all_rewards[-5:]) if len(all_rewards) >= 5 else np.mean(all_rewards)

    def _init_hyperparameters(self, hyperparameters):
        self.max_time_steps_per_episode = 100

        for param, val in hyperparameters.items():
            if isinstance(val, str):
                exec(f'self.{param} = "{val}"')
            else:
                exec(f'self.{param} = {val}')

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

        log_file = open(f"{self.seed}_d{self.days_to_irr}_{self.model_type}_training_log.txt", "a")

        print(file=log_file, flush=True)
        print(f"-------------------- Iteration #{i_so_far} --------------------", file=log_file, flush=True)
        print(f"Average Episodic Return: {avg_ep_rewards:.2f}", file=log_file, flush=True)
        print(f"Average Validation Return: {avg_validation_reward:.2f}", file=log_file, flush=True)
        print(f"Average Actor Loss: {avg_actor_loss:.5f}", file=log_file, flush=True)
        print(f"Average Critic Loss: {avg_critic_loss:.5f}", file=log_file, flush=True)
        print(f"Average Alpha Loss: {avg_alpha_loss:.5f}", file=log_file, flush=True)
        print(f"Current Alpha: {self.alpha:.4f}", file=log_file, flush=True)
        print(f"Buffer Size: {len(self.replay_buffer)}", file=log_file, flush=True)
        print(f"Time steps So Far: {t_so_far}", file=log_file, flush=True)
        print(f"Iteration took: {delta_t:.2f} secs", file=log_file, flush=True)
        print(f"------------------------------------------------------", file=log_file, flush=True)
        print(file=log_file, flush=True)
        log_file.close()
