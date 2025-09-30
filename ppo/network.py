import torch
from torch import nn
from torch.nn.functional import relu, tanh
import numpy as np


def orthogonal_init(layer, gain=1.0):
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, gain)
        if layer.bias is not None:
            nn.init.constant_(layer.bias, 0)

class CriticFeedForwardNN(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.model_type = 'CriticFeedforward'
        self.layer1 = nn.Linear(in_dim, 64)
        self.layer2 = nn.Linear(64, 64)
        self.layer3 = nn.Linear(64, out_dim)

        self.apply(lambda m: orthogonal_init(m, gain=nn.init.calculate_gain('tanh')))

    def forward(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.Tensor(obs)

        out = tanh(self.layer1(obs))
        out = tanh(self.layer2(out))
        out = self.layer3(out)

        return out

class ActorFeedForwardDiscreteNN(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.model_type = 'ActorFeedforwardDisc'
        self.layer1 = nn.Linear(in_dim, 64)
        self.layer2 = nn.Linear(64, 64)
        self.layer3 = nn.Linear(64, out_dim)

        self.apply(lambda m: orthogonal_init(m, gain=nn.init.calculate_gain('tanh')))

    def forward(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.Tensor(obs)

        out = tanh(self.layer1(obs))
        out = tanh(self.layer2(out))
        out = self.layer3(out)

        return out

class ActorFeedForwardContNN(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.model_type = 'ActorFeedforwardCont'
        self.layer1 = nn.Linear(in_dim, 64)
        self.layer2 = nn.Linear(64, 64)
        self.layer3 = nn.Linear(64, out_dim)
        self.log_std = nn.Parameter(torch.zeros(out_dim))

        self.apply(lambda m: orthogonal_init(m, gain=nn.init.calculate_gain('tanh')))

    def forward(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.Tensor(obs)

        out = tanh(self.layer1(obs))
        out = tanh(self.layer2(out))
        mean = self.layer3(out)
        # expand to match the batch size
        log_std = self.log_std.expand_as(mean)
        std = torch.exp(log_std)

        return mean, std
