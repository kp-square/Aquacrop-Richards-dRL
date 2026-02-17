import torch
from collections import deque


class ReplayBuffer:
    def __init__(
        self,
        buffer_size: int,
        state_shape: tuple,
        device: str = "cpu",
        state_dtype=torch.float32,
        action_dtype=torch.long,
        reward_dtype=torch.float32,
        done_dtype=torch.bool,
    ):
        self.buffer_size = int(buffer_size)
        self.state_shape = tuple(state_shape)
        self.device = device

        self.state_dtype = state_dtype
        self.action_dtype = action_dtype
        self.reward_dtype = reward_dtype
        self.done_dtype = done_dtype

        self.trajectories = deque()
        self.total_transitions = 0

    def add_trajectory(self, states, actions, rewards, dones):
        if len(actions) == 0:
            return

        if len(states) != len(actions) + 1:
            raise ValueError("Trajectory must satisfy len(states) == len(actions) + 1")
        if len(rewards) != len(actions) or len(dones) != len(actions):
            raise ValueError("Actions, rewards, and dones must have identical lengths")

        traj_len = len(actions)
        if traj_len > self.buffer_size:
            return

        states_t = torch.as_tensor(states, dtype=self.state_dtype, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=self.action_dtype, device=self.device)
        rewards_t = torch.as_tensor(rewards, dtype=self.reward_dtype, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=self.done_dtype, device=self.device)

        while self.total_transitions + traj_len > self.buffer_size and len(self.trajectories) > 0:
            oldest = self.trajectories.popleft()
            self.total_transitions -= oldest["length"]

        self.trajectories.append(
            {
                "states": states_t,      # T + 1
                "actions": actions_t,    # T
                "rewards": rewards_t,    # T
                "dones": dones_t,        # T
                "length": traj_len,
            }
        )
        self.total_transitions += traj_len

    def sample(self, batch_size: int, n_step: int, gamma: float):
        if len(self.trajectories) == 0:
            raise ValueError("Cannot sample from empty buffer")
        if n_step < 1:
            raise ValueError("n_step must be >= 1")

        b = min(batch_size, self.total_transitions)
        traj_indices = torch.randint(0, len(self.trajectories), (b,), device=self.device)

        sampled_states = []
        sampled_actions = []
        sampled_rewards = []
        sampled_next_states = []
        sampled_dones = []
        sampled_discounts = []

        for traj_idx in traj_indices.tolist():
            traj = self.trajectories[traj_idx]
            traj_len = traj["length"]

            start_idx = torch.randint(0, traj_len - n_step + 1, (1,), device=self.device).item()

            cumulative_reward = torch.tensor(0.0, dtype=self.reward_dtype, device=self.device)
            discount = torch.tensor(1.0, dtype=self.reward_dtype, device=self.device)
            is_terminal = False
            used_steps = 0

            for k in range(n_step):
                pos = start_idx + k
                cumulative_reward = cumulative_reward + discount * traj["rewards"][pos]
                used_steps += 1

                if bool(traj["dones"][pos].item()):
                    is_terminal = True
                    break

                discount = discount * gamma

            bootstrap_idx = start_idx + used_steps
            sampled_states.append(traj["states"][start_idx])
            sampled_actions.append(traj["actions"][start_idx])
            sampled_rewards.append(cumulative_reward)
            sampled_next_states.append(traj["states"][bootstrap_idx])
            sampled_dones.append(is_terminal)
            sampled_discounts.append(
                discount if not is_terminal else torch.tensor(0.0, dtype=self.reward_dtype, device=self.device)
            )

        batch = {
            "state": torch.stack(sampled_states, dim=0),
            "action": torch.stack(sampled_actions, dim=0),
            "reward": torch.stack(sampled_rewards, dim=0),
            "next_state": torch.stack(sampled_next_states, dim=0),
            "done": torch.as_tensor(sampled_dones, dtype=self.done_dtype, device=self.device),
            "discount": torch.stack(sampled_discounts, dim=0),
        }
        return batch

    def __len__(self):
        return self.total_transitions
