import torch
from torch import nn
from torch.nn.functional import silu
import numpy as np

LOG_STD_MIN = -20
LOG_STD_MAX = 2


class SoftQNetwork(nn.Module):
    """Twin Q-Network for SAC (Soft Actor-Critic)."""
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.model_type = 'SoftQNetwork'

        # Q1 network
        self.q1_layer1 = nn.Linear(obs_dim + action_dim, 120)
        self.q1_layer2 = nn.Linear(120, 84)
        self.q1_layer3 = nn.Linear(84, 1)

        # Q2 network
        self.q2_layer1 = nn.Linear(obs_dim + action_dim, 120)
        self.q2_layer2 = nn.Linear(120, 84)
        self.q2_layer3 = nn.Linear(84, 1)

        self._init_weights()

    def _init_weights(self):
        for layer in [self.q1_layer1, self.q1_layer2, self.q2_layer1, self.q2_layer2]:
            nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain('relu'))
            nn.init.constant_(layer.bias, 0)

        for layer in [self.q1_layer3, self.q2_layer3]:
            nn.init.uniform_(layer.weight, -0.01, 0.01)
            nn.init.constant_(layer.bias, 0)

    def forward(self, obs, action):
        if isinstance(obs, np.ndarray):
            obs = torch.Tensor(obs)
        if isinstance(action, np.ndarray):
            action = torch.Tensor(action)

        x = torch.cat([obs, action], dim=-1)

        # Q1 forward
        q1 = silu(self.q1_layer1(x))
        q1 = silu(self.q1_layer2(q1))
        q1 = self.q1_layer3(q1)

        # Q2 forward
        q2 = silu(self.q2_layer1(x))
        q2 = silu(self.q2_layer2(q2))
        q2 = self.q2_layer3(q2)

        return q1, q2


class GaussianActor(nn.Module):
    """Gaussian policy network for continuous actions with tanh squashing."""
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.model_type = 'GaussianActor'

        self.layer1 = nn.Linear(obs_dim, 120)
        self.layer2 = nn.Linear(120, 84)
        self.mean_layer = nn.Linear(84, action_dim)
        self.log_std_layer = nn.Linear(84, action_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.layer1.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.constant_(self.layer1.bias, 0)
        nn.init.xavier_uniform_(self.layer2.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.constant_(self.layer2.bias, 0)

        nn.init.uniform_(self.mean_layer.weight, -0.01, 0.01)
        nn.init.constant_(self.mean_layer.bias, 0)
        nn.init.uniform_(self.log_std_layer.weight, -0.01, 0.01)
        nn.init.constant_(self.log_std_layer.bias, 0)

    def forward(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.Tensor(obs)

        x = silu(self.layer1(obs))
        x = silu(self.layer2(x))

        mean = self.mean_layer(x)
        log_std = self.log_std_layer(x)
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)

        return mean, log_std

    def sample(self, obs, deterministic=False):
        """Sample action with reparameterization trick and tanh squashing."""
        mean, log_std = self.forward(obs)
        std = log_std.exp()

        if deterministic:
            # For evaluation, use mean action
            action = torch.tanh(mean)
            # Scale from [-1, 1] to [0, 1] for AquaCrop environment
            action = (action + 1) / 2
            return action, torch.zeros_like(action).sum(-1)

        # Reparameterization trick
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()  # Sample with gradient

        # Tanh squashing
        y_t = torch.tanh(x_t)

        # Scale from [-1, 1] to [0, 1] for AquaCrop environment
        action = (y_t + 1) / 2

        # Log probability with correction for tanh squashing
        log_prob = normal.log_prob(x_t)
        # Correction for tanh squashing (Jacobian)
        log_prob -= torch.log(1 - y_t.pow(2) + 1e-6)
        log_prob = log_prob.sum(-1, keepdim=True)

        return action, log_prob


class DiscreteActor(nn.Module):
    """Discrete policy network for SAC with discrete actions."""
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.model_type = 'DiscreteActor'

        self.layer1 = nn.Linear(obs_dim, 120)
        self.layer2 = nn.Linear(120, 84)
        self.layer3 = nn.Linear(84, action_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.layer1.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.constant_(self.layer1.bias, 0)
        nn.init.xavier_uniform_(self.layer2.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.constant_(self.layer2.bias, 0)
        nn.init.uniform_(self.layer3.weight, -0.01, 0.01)
        nn.init.constant_(self.layer3.bias, 0)

    def forward(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.Tensor(obs)

        x = silu(self.layer1(obs))
        x = silu(self.layer2(x))
        logits = self.layer3(x)

        return logits

    def sample(self, obs, deterministic=False):
        """Sample discrete action."""
        logits = self.forward(obs)
        probs = torch.softmax(logits, dim=-1)

        if deterministic:
            action = torch.argmax(probs, dim=-1)
            return action, torch.zeros(obs.shape[0] if obs.dim() > 1 else 1)

        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        # For entropy calculation in SAC discrete
        entropy = -(probs * torch.log(probs + 1e-8)).sum(-1)

        return action, log_prob, probs, entropy


class DiscreteQNetwork(nn.Module):
    """Q-Network for discrete actions - outputs Q-value for each action."""
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.model_type = 'DiscreteQNetwork'

        # Q1 network
        self.q1_layer1 = nn.Linear(obs_dim, 120)
        self.q1_layer2 = nn.Linear(120, 84)
        self.q1_layer3 = nn.Linear(84, action_dim)

        # Q2 network
        self.q2_layer1 = nn.Linear(obs_dim, 120)
        self.q2_layer2 = nn.Linear(120, 84)
        self.q2_layer3 = nn.Linear(84, action_dim)

        self._init_weights()

    def _init_weights(self):
        for layer in [self.q1_layer1, self.q1_layer2, self.q2_layer1, self.q2_layer2]:
            nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain('relu'))
            nn.init.constant_(layer.bias, 0)

        for layer in [self.q1_layer3, self.q2_layer3]:
            nn.init.uniform_(layer.weight, -0.01, 0.01)
            nn.init.constant_(layer.bias, 0)

    def forward(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.Tensor(obs)

        # Q1 forward
        q1 = silu(self.q1_layer1(obs))
        q1 = silu(self.q1_layer2(q1))
        q1 = self.q1_layer3(q1)

        # Q2 forward
        q2 = silu(self.q2_layer1(obs))
        q2 = silu(self.q2_layer2(q2))
        q2 = self.q2_layer3(q2)

        return q1, q2
