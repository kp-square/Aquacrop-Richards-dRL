import torch
from torch import nn
from torch.nn.functional import silu, softplus
import numpy as np


class CriticFeedForwardNN(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.model_type = 'CriticFeedforward'
        self.layer1 = nn.Linear(in_dim, 120)
        self.layer2 = nn.Linear(120, 84)
        self.layer3 = nn.Linear(84, out_dim)

        # Initialize hidden layers with Xavier
        nn.init.xavier_uniform_(self.layer1.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.constant_(self.layer1.bias, 0)
        nn.init.xavier_uniform_(self.layer2.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.constant_(self.layer2.bias, 0)

        # --- RL-SPECIFIC TWEAK ---
        # Initialize the final layer with very small weights for a near-uniform initial policy
        nn.init.uniform_(self.layer3.weight, -0.01, 0.01)
        nn.init.constant_(self.layer3.bias, 0)

    def forward(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.Tensor(obs)

        out = silu(self.layer1(obs))
        out = silu(self.layer2(out))
        out = self.layer3(out)

        return out


class ActorFeedForwardDiscreteNN(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.model_type = 'ActorFeedforwardDisc'
        self.layer1 = nn.Linear(in_dim, 120)
        self.layer2 = nn.Linear(120, 84)
        self.layer3 = nn.Linear(84, out_dim)

        # Initialize hidden layers with Xavier
        nn.init.xavier_uniform_(self.layer1.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.constant_(self.layer1.bias, 0)
        nn.init.xavier_uniform_(self.layer2.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.constant_(self.layer2.bias, 0)

        # --- RL-SPECIFIC TWEAK ---
        # Initialize the final layer with very small weights for a near-uniform initial policy
        nn.init.uniform_(self.layer3.weight, -0.01, 0.01)
        nn.init.constant_(self.layer3.bias, 0)

    def forward(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.Tensor(obs)

        out = silu(self.layer1(obs))
        out = silu(self.layer2(out))
        out = self.layer3(out)

        return out


class ActorFeedForwardContNN(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.model_type = 'ActorFeedforwardCont'
        self.layer1 = nn.Linear(in_dim, 120)
        self.layer2 = nn.Linear(120, 84)
        self.fc_mean = nn.Linear(84, out_dim)
        self.fc_log_std = nn.Linear(84, out_dim)

        # Initialize hidden layers with Xavier
        nn.init.xavier_uniform_(self.layer1.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.constant_(self.layer1.bias, 0)
        nn.init.xavier_uniform_(self.layer2.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.constant_(self.layer2.bias, 0)

        # Initialize the final layer with very small weights for a near-uniform initial policy
        nn.init.uniform_(self.fc_mean.weight, -0.01, 0.01)
        nn.init.constant_(self.fc_mean.bias, 0)

        nn.init.uniform_(self.fc_log_std.weight, -0.01, 0.01)
        nn.init.constant_(self.fc_log_std.bias, 0)


    def forward(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.Tensor(obs)

        out = silu(self.layer1(obs))
        out = silu(self.layer2(out))
        mean_raw = self.fc_mean(out)
        tanh_out = torch.tanh(mean_raw)
        mean = tanh_out
        
        log_std = self.fc_log_std(out)
        log_std = torch.clamp(log_std, min=-5, max=1)
        std = torch.exp(log_std)
        
        return mean, std
