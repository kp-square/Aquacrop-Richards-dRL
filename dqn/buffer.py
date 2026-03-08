import torch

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

        self.states = torch.zeros((self.buffer_size, *self.state_shape),
                                  dtype=state_dtype, device=self.device)
        self.next_states = torch.zeros_like(self.states)

        # actions can be scalar (shape=()) or vector
        self.actions = torch.zeros((self.buffer_size,), dtype=action_dtype, device=self.device)
        self.rewards = torch.zeros((self.buffer_size,), dtype=reward_dtype, device=self.device)
        self.dones = torch.zeros((self.buffer_size,), dtype=done_dtype, device=self.device)
        self.is_expert = torch.zeros((self.buffer_size,), dtype=torch.bool, device=self.device)

        self.length = 0
        self.pos = 0

    def add(self, state, action, reward, next_state, done, is_expert=False):
        # convert inputs to tensors on the same device (do not change dtype here)
        s_t = torch.as_tensor(state, device=self.device)
        ns_t = torch.as_tensor(next_state, device=self.device)
        a_t = torch.as_tensor(action, device=self.device)
        r_t = torch.as_tensor(reward, device=self.device)
        d_t = torch.as_tensor(done, device=self.device)
        ie_t = torch.as_tensor(is_expert, device=self.device)

        # ensure shapes match — copy_ raises a helpful error if shapes mismatch
        self.states[self.pos].copy_(s_t)
        self.next_states[self.pos].copy_(ns_t)

        # actions may be scalar -> ensure shape compatibility
        if self.actions.dim() == 1 and a_t.dim() == 0:
            self.actions[self.pos] = a_t
        else:
            self.actions[self.pos].copy_(a_t.view(self.action_shape))

        self.rewards[self.pos] = r_t
        self.dones[self.pos] = d_t
        self.is_expert[self.pos] = ie_t

        # update counters (only once)
        self.pos = (self.pos + 1) % self.buffer_size
        if self.length < self.buffer_size:
            self.length += 1

    def sample(self, batch_size: int):
        if self.length == 0:
            raise ValueError("Cannot sample from empty buffer")
        b = min(batch_size, self.length)
        idx = torch.randint(0, self.length, (b,), device=self.device)

        batch = {
            "state": self.states[idx],
            "action": self.actions[idx],
            "reward": self.rewards[idx],
            "next_state": self.next_states[idx],
            "done": self.dones[idx],
            "is_expert": self.is_expert[idx],
        }
        return batch

    def __len__(self):
        return self.length
