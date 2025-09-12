import gymnasium as gym
import time
import numpy as np
from torch.optim import Adam
from torch.distributions import MultivariateNormal
import torch
import random


class PPO:
    def __init__(self, policy_class, env, **hyperparameters):
        assert (type(env.observation_space) is gym.spaces.Box)
        assert (type(env.action_space) is gym.spaces.Box)

        self._init_hyperparameters(hyperparameters)

        self.env = env
        self.obs_dim = env.observation_space.shape[0]
        self.action_dim = env.action_space.shape[0]

        self.actor = policy_class(self.obs_dim, self.action_dim)  # predicts action probability
        self.critic = policy_class(self.obs_dim, 1)  # evaluates the action

        self.actor_optim = Adam(self.actor.parameters(), lr=self.lr)
        self.critic_optim = Adam(self.critic.parameters(), lr=self.lr)

        self.cov_var = torch.full(size=(self.action_dim,), fill_value=0.5)
        self.covariance_matrix = torch.diag(self.cov_var)

        self.logger = {
            'delta_t': time.time_ns(),
            'time_steps_so_far': 0,
            'iterations_so_far': 0,
            'batch_length': [],
            'batch_returns': [],
            'actor_losses': []
        }

    def rollout(self):
        batch_obs = []
        batch_acts = []
        batch_log_probs = []
        batch_rewards = []
        batch_lengths = []
        without_replacement = list(range(self.episodes_per_batch))
        random.shuffle(without_replacement)
        ep_rewards = []
        batch_ep_t = 0
        while batch_ep_t < self.episodes_per_batch:
            ep_rewards = []
            obs, _ = self.env.reset(options = without_replacement[batch_ep_t])
            done = False

            for ep_t in range(self.max_time_steps_per_episode):

                batch_obs.append(obs)
                action, log_probs = self.get_action(obs)
                obs, rewards, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                ep_rewards.append(rewards)
                batch_acts.append(action)
                batch_log_probs.append(log_probs)

                if done:
                    break

            batch_lengths.append(ep_t + 1)
            batch_rewards.append(ep_rewards)
            batch_ep_t += 1

        batch_obs = torch.from_numpy(np.array(batch_obs, dtype=np.float32))
        batch_acts = torch.from_numpy(np.array(batch_acts, dtype=np.float32))
        batch_log_probs = torch.from_numpy(np.array(batch_log_probs, dtype=np.float32))
        batch_rewards_to_go = self.compute_rewards_to_go(batch_rewards)

        self.logger['batch_rewards'] = batch_rewards
        self.logger['batch_lengths'] = batch_lengths

        return batch_obs, batch_acts, batch_log_probs, batch_rewards_to_go, batch_lengths

    def compute_rewards_to_go(self, batch_rewards):
        batch_rewards_to_go = []

        for ep_rewards in reversed(batch_rewards):
            discounted_reward = 0
            for reward in reversed(ep_rewards):
                discounted_reward = reward + discounted_reward * self.gamma
                batch_rewards_to_go.insert(0, discounted_reward)

        batch_rewards_to_go = torch.from_numpy(np.array(batch_rewards_to_go, dtype=np.float32))
        return batch_rewards_to_go

    def get_action(self, obs):
        mean = self.actor(obs)
        dist = MultivariateNormal(mean, self.covariance_matrix)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.detach().numpy(), log_prob.detach()

    def evaluate(self, batch_obs, batch_acts):
        critic_values = self.critic(batch_obs).squeeze()

        mean = self.actor(batch_obs)
        dist = MultivariateNormal(mean, self.covariance_matrix)
        log_probs = dist.log_prob(batch_acts)

        return critic_values, log_probs

    def learn(self, total_time_steps):

        print(f"Learning... Running {self.max_time_steps_per_episode} time steps per episode, ", end='')
        print(f"{self.episodes_per_batch} episodes per batch for a total of {total_time_steps} time steps")

        time_steps_so_far = 0
        iterations_so_far = 0

        while time_steps_so_far < total_time_steps:
            batch_obs, batch_acts, batch_log_probs, batch_rewards_to_go, batch_length = self.rollout()
            time_steps_so_far += np.sum(batch_length)
            iterations_so_far += 1

            self.logger['time_steps_so_far'] = time_steps_so_far
            self.logger['iterations_so_far'] = iterations_so_far

            critic_values, _ = self.evaluate(batch_obs, batch_acts)
            advantages = batch_rewards_to_go - critic_values.detach()

            # normalize the advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-10)

            for _ in range(self.n_updates_per_iteration):
                critic_values, curr_log_probs = self.evaluate(batch_obs, batch_acts)

                # compute r(theta) * A(t)
                ratios = torch.exp(curr_log_probs - batch_log_probs)
                surr1 = ratios * advantages

                # compute clipped value
                surr2 = torch.clamp(ratios, 1 - self.clip, 1 + self.clip) * advantages

                actor_loss = (-torch.min(surr1, surr2)).mean()
                critic_loss = torch.nn.MSELoss()(critic_values, batch_rewards_to_go)

                self.actor_optim.zero_grad()
                actor_loss.backward(retain_graph=True)
                self.actor_optim.step()

                self.critic_optim.zero_grad()
                critic_loss.backward(retain_graph=True)
                self.critic_optim.step()

                self.logger['actor_losses'].append(actor_loss.detach())

            self._log_summary()

            if iterations_so_far % self.save_freq == 0:
                torch.save(self.actor.state_dict(), f'./{self.seed}_ppo_actor.pth')
                torch.save(self.critic.state_dict(), f'./{self.seed}_ppo_critic.pth')

    def _init_hyperparameters(self, hyperparameters):
        self.episodes_per_batch = 5
        self.max_time_steps_per_episode = 25
        self.n_updates_per_iteration = 5
        self.lr = 0.005
        self.gamma = 0.95
        self.clip = 0.2

        self.seed = 45
        self.save_freq = 10

        for param, val in hyperparameters.items():
            exec('self.' + param + ' = ' + str(val))

        if self.seed is not None:
            assert (type(self.seed) is int)

            torch.manual_seed(self.seed)
            np.random.seed(self.seed)
            print(f"Successfully set seed to {self.seed}")

    def _log_summary(self):
        delta_t = self.logger['delta_t']
        self.logger['delta_t'] = time.time_ns()
        delta_t = (self.logger['delta_t'] - delta_t) / 1e9
        delta_t = str(round(delta_t, 2))

        t_so_far = self.logger['time_steps_so_far']
        i_so_far = self.logger['iterations_so_far']
        avg_ep_lens = np.mean(self.logger['batch_lengths'])
        avg_ep_rewards = np.mean([np.sum(ep_rewards) for ep_rewards in self.logger['batch_rewards']])
        avg_actor_loss = np.mean([losses.float().mean() for losses in self.logger['actor_losses']])

        # Round decimal places for more aesthetic logging messages
        avg_ep_lens = str(round(avg_ep_lens, 2))
        avg_ep_rewards = str(round(avg_ep_rewards, 2))
        avg_actor_loss = str(round(avg_actor_loss, 5))

        log_file = open(f"{self.seed}_training_log.txt", "a")
        # Print logging statements
        print(file=log_file, flush=True)
        print(f"-------------------- Iteration #{i_so_far} --------------------", file=log_file, flush=True)
        print(f"Average Episodic Length: {avg_ep_lens}", file=log_file, flush=True)
        print(f"Average Episodic Return: {avg_ep_rewards}", file=log_file,  flush=True)
        print(f"Average Loss: {avg_actor_loss}", file=log_file,  flush=True)
        print(f"Time steps So Far: {t_so_far}", file=log_file, flush=True)
        print(f"Iteration took: {delta_t} secs", file=log_file, flush=True)
        print(f"------------------------------------------------------", file=log_file, flush=True)
        print(file=log_file, flush=True)

        # Reset batch-specific logging data
        self.logger['batch_lengths'] = []
        self.logger['batch_rewards'] = []
        self.logger['actor_losses'] = []


