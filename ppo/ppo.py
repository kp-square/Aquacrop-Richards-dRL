import gymnasium as gym
import time
import numpy as np
from torch.optim import Adam
from torch.distributions import MultivariateNormal
import torch
import random
from concurrent.futures import ProcessPoolExecutor
import hashlib
from multiprocessing import get_context
ctx = get_context('spawn')

def get_action(actor, obs, deterministic = False, action_space_type='Box'):
    if action_space_type == 'Box':
        mean, std = actor(obs)
        #covariance_matrix = torch.diag(std**2)
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        if deterministic:
            return mean.detach().numpy(), 1.0, 0.0

    else:
        logits = actor(obs)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        if deterministic:
            return logits.detach().numpy(), 1.0, 0.0

    return action.detach().numpy(), log_prob.detach(), entropy.detach()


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
    for ep_t in range(max_time_steps_per_episode):
        ep_obs.append(obs)
        with torch.no_grad():
            action, log_probs, _ = get_action(actor, obs, deterministic, action_type)
            val = critic(obs).squeeze(-1)
        obs, rewards, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        ep_dones.append(done)
        ep_rewards.append(rewards)
        ep_acts.append(action)
        ep_log_probs.append(log_probs)
        ep_vals.append(val.item())
        if done:
            ep_done = True
            break

    actor.train()
    ep_length = ep_t + 1
    return ep_obs, ep_acts, ep_rewards, ep_length, ep_log_probs, ep_dones, ep_vals


def worker_unpacker(params):
    seed = params[-1]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return run_episode_and_get_results(*params)


class PPO:
    def __init__(self, policy_class, critic_class, envs, **hyperparameters):
        assert (type(envs[0].observation_space) is gym.spaces.Box)
        assert (type(envs[0].action_space) is gym.spaces.Box or type(envs[0].action_space) is gym.spaces.Discrete)
        self.parallel = False
        self.use_richards = False

        self.batch_size = 54 * 8
        self.deterministic = False
        self.lamda = 0.98
        self.ent_coef = 0.01
        self.max_grad_norm = 0.5
        self.target_kl = 0.02
        self.number_of_training_years = 16
        self.log_results = False

        # Set Hyperparameters
        self._init_hyperparameters(hyperparameters)
        self.envs = envs
        self.obs_dim = envs[0].observation_space.shape[0]
        if type(envs[0].action_space) is gym.spaces.Box:
            self.action_dim = envs[0].action_space.shape[0]
        else:
            self.action_dim = envs[0].action_space.n
        self.action_space_type = 'Box' if type(envs[0].action_space) is gym.spaces.Box else 'Discrete'
        self.actor = policy_class(self.obs_dim, self.action_dim)  # predicts action probability
        self.critic = critic_class(self.obs_dim, 1)  # evaluates the action

        self.actor_optim = Adam(self.actor.parameters(), lr=self.lr)
        self.critic_optim = Adam(self.critic.parameters(), lr=self.lr)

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
        }

    def rollout(self):
        batch_obs = []
        batch_acts = []
        batch_log_probs = []
        batch_rewards = []
        batch_lengths = []
        batch_done = []
        batch_vals = []
        without_replacement = [i % self.number_of_training_years for i in (range(self.episodes_per_batch))]
        random.seed(self.counter)
        random.shuffle(without_replacement)
        params = []
        if self.parallel:
            for i, _num in enumerate(without_replacement):
                params.append(
                    (self.envs[_num], self.actor, self.critic, _num, self.max_time_steps_per_episode, self.seed + i, self.deterministic))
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
            for i,_num in enumerate(without_replacement):
                ep_obs, ep_acts, ep_rewards, ep_length, ep_log_probs, ep_dones, ep_vals = run_episode_and_get_results(self.envs[_num],
                                                                                                   self.actor, self.critic, _num,
                                                                                                   self.max_time_steps_per_episode,
                                                                                                   self.seed+i, self.deterministic)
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
        batch_rewards_to_go = self.compute_rewards_to_go(batch_rewards)
        indiv_rewards = [max(rw) for rw in batch_rewards]
        reward_sum = sum([max(rw) for rw in batch_rewards])
        self.logger['batch_rewards'] = batch_rewards
        self.logger['batch_lengths'] = batch_lengths
        with open('obs_store_no_rain.txt', 'a') as f:
            for batch in batch_obs:
                f.writelines(str(np.round(batch.numpy(), 4)))
        return batch_obs, batch_acts, batch_log_probs, batch_rewards, batch_rewards_to_go, batch_lengths, batch_vals, batch_done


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
                last_adv = advantage
                advantages.insert(0, advantage)
                target.insert(0, advantage + ep_vals[t])

            targets.extend(target)
            batch_advantages.extend(advantages)

        return torch.tensor(batch_advantages, dtype=torch.float), torch.tensor(targets, dtype=torch.float)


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

        if self.deterministic:
            return mean.detach().numpy(), 1.0
        return action.detach().numpy(), log_prob.detach()

    def evaluate(self, batch_obs, batch_acts):
        critic_values = self.critic(batch_obs).squeeze()

        if self.action_space_type == 'Box':
            mean, std = self.actor(batch_obs)
            #covariance_matrix = torch.diag(std**2)
            dist = torch.distributions.Normal(mean, std)
            log_prob = dist.log_prob(batch_acts)
            entropy = dist.entropy()
        else:
            logits = self.actor(batch_obs)
            dist = torch.distributions.Categorical(logits=logits)
            log_prob = dist.log_prob(batch_acts)
            entropy = dist.entropy()

        return critic_values, log_prob, entropy

    def learn(self, total_time_steps):

        print(f"Learning... Running {self.max_time_steps_per_episode} time steps per episode, ", end='')
        print(f"{self.episodes_per_batch} episodes per batch for a total of {total_time_steps} time steps")
        all_rewards = []
        time_steps_so_far = 0
        iterations_so_far = 0
        # Training Loop
        while time_steps_so_far < total_time_steps:
            self.actor.eval()
            self.critic.eval()
            batch_obs, batch_acts, batch_log_probs, batch_rewards, batch_rewards_to_go, batch_length, batch_vals, batch_dones = self.rollout()
            self.actor.train()
            self.critic.train()
            time_steps_so_far += np.sum(batch_length)
            iterations_so_far += 1

            self.logger['time_steps_so_far'] = time_steps_so_far
            self.logger['iterations_so_far'] = iterations_so_far

            # critic_values, _ = self.evaluate(batch_obs, batch_acts)
            # advantages = batch_rewards_to_go - critic_values.detach()
            advantages, targets = self.calculate_gae(batch_rewards, batch_vals, batch_dones)

            # normalize the advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-10)

            totals = len(batch_length)
            assert (totals % self.batch_size == 0)

            for g in self.actor_optim.param_groups:
                g['lr'] = self.lr * ((total_time_steps - time_steps_so_far)/total_time_steps)

            for g in self.critic_optim.param_groups:
                g['lr'] = self.lr * ((total_time_steps - time_steps_so_far)/total_time_steps)

            for _ in range(self.n_updates_per_iteration):
                start = 0
                end = 0
                iters = len(batch_length) // self.batch_size
                actor_losses = []
                critic_losses = []
                approx_kls = []
                for k in range(iters):
                    sub_batch_size = sum(batch_length[k * self.batch_size : (k+1) * self.batch_size])
                    end += sub_batch_size
                    critic_values, curr_log_probs, entropy = self.evaluate(batch_obs[start:end], batch_acts[start:end])

                    # compute r(theta) * A(t)
                    logratios = curr_log_probs - batch_log_probs[start:end]
                    ratios = torch.exp(logratios)
                    approx_kl = ((ratios - 1) - logratios).mean()
                    approx_kls.append(approx_kl.detach().numpy())
                    surr1 = ratios * advantages[start:end]

                    # compute clipped value
                    surr2 = torch.clamp(ratios, 1 - self.clip, 1 + self.clip) * advantages[start:end]

                    actor_loss = -torch.min(surr1, surr2).mean()
                    critic_loss = torch.nn.MSELoss()(critic_values, targets[start:end])

                    entropy_loss = entropy.mean()
                    actor_loss = actor_loss - self.ent_coef * entropy_loss

                    self.actor_optim.zero_grad()
                    actor_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                    self.actor_optim.step()

                    self.critic_optim.zero_grad()
                    critic_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                    self.critic_optim.step()

                    actor_losses.append(actor_loss.detach())
                    critic_losses.append(critic_loss.detach())

                    start = end
                if np.mean(approx_kls) > self.target_kl:
                    break

                self.logger['actor_losses'].append(actor_losses)
                self.logger['critic_losses'].append(critic_losses)

            if self.log_results:
                self._log_summary()
            self.counter += 1

            if iterations_so_far % self.save_freq == 0:
                if self.use_richards:
                    torch.save(self.actor.state_dict(), f'./{self.seed}_richards_ppo_actor.pth')
                    torch.save(self.critic.state_dict(), f'./{self.seed}_richards_ppo_critic.pth')
                else:
                    torch.save(self.actor.state_dict(), f'./{self.seed}_ppo_actor.pth')
                    torch.save(self.critic.state_dict(), f'./{self.seed}_ppo_critic.pth')

            avg_ep_rewards = np.mean([np.sum(ep_rewards) for ep_rewards in self.logger['batch_rewards']])
            all_rewards.append(avg_ep_rewards)

        return np.mean(all_rewards)


    def _init_hyperparameters(self, hyperparameters):
        self.episodes_per_batch = 1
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
        avg_ep_lens = np.mean(self.logger['batch_lengths'])
        avg_ep_rewards = np.mean([np.sum(ep_rewards) for ep_rewards in self.logger['batch_rewards']])
        max_reward = np.max([np.sum(ep_rewards) for ep_rewards in self.logger['batch_rewards']])
        avg_actor_loss = np.mean([np.mean(losses) for losses in self.logger['actor_losses']])
        avg_critic_loss = np.mean([np.mean(losses) for losses in self.logger['critic_losses']])

        # Round decimal places for more aesthetic logging messages
        avg_ep_lens = str(round(avg_ep_lens, 2))
        avg_ep_rewards = str(round(avg_ep_rewards, 2))
        avg_actor_loss = str(round(avg_actor_loss, 5))
        avg_critic_loss = str(round(avg_critic_loss, 5))

        if self.use_richards:
            log_file = open(f"{self.seed}_richards_training_log.txt", "a")
        else:
            log_file = open(f"{self.seed}_training_log.txt", "a")

        # Print logging statements
        print(file=log_file, flush=True)
        print(f"-------------------- Iteration #{i_so_far} --------------------", file=log_file, flush=True)
        print(f"Average Episodic Length: {avg_ep_lens}", file=log_file, flush=True)
        print(f"Average Episodic Return: {avg_ep_rewards}", file=log_file, flush=True)
        print(f"Maximum Episodic Return: {max_reward}", file=log_file, flush=True)
        print(f"Average Actor Loss: {avg_actor_loss}", file=log_file, flush=True)
        print(f"Average Critic Loss: {avg_critic_loss}", file=log_file, flush=True)
        print(f"Time steps So Far: {t_so_far}", file=log_file, flush=True)
        print(f"Iteration took: {delta_t} secs", file=log_file, flush=True)
        print(f"------------------------------------------------------", file=log_file, flush=True)
        print(file=log_file, flush=True)

        # Reset batch-specific logging data
        self.logger['batch_lengths'] = []
        self.logger['batch_rewards'] = []
        self.logger['actor_losses'] = []
        self.logger['critic_losses'] = []
