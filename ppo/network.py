import torch
from torch import nn
from torch.nn.functional import relu
import numpy as np


class FeedForwardNN(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.model_type = 'Feedforward'
        self.layer1 = nn.Linear(in_dim, 64)
        self.layer2 = nn.Linear(64, 64)
        self.layer3 = nn.Linear(64, out_dim)

    def forward(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.Tensor(obs)

        out = relu(self.layer1(obs))
        out = relu(self.layer2(out))
        out = self.layer3(out)

        return out
