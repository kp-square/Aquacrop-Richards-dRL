import torch
import torch.nn as nn
import numpy as np
import math
from torch.nn.functional import silu

class QNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()

        self.layer1 = nn.Linear(obs_dim, 120)
        self.layer2 = nn.Linear(120, 84)
        self.layer3 = nn.Linear(84, act_dim)

        # PPO-friendly init: orthogonal + sqrt(2) gain for hidden layers (works well with SiLU)
        nn.init.orthogonal_(self.layer1.weight, gain=math.sqrt(2))
        nn.init.constant_(self.layer1.bias, 0.0)

        nn.init.orthogonal_(self.layer2.weight, gain=math.sqrt(2))
        nn.init.constant_(self.layer2.bias, 0.0)

        # Critic head: not tiny (so values can learn quickly)
        nn.init.orthogonal_(self.layer3.weight, gain=1.0)
        nn.init.constant_(self.layer3.bias, 0.0)


    def forward(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.Tensor(obs)

        out = silu(self.layer1(obs))
        out = silu(self.layer2(out))
        out = self.layer3(out)

        return out

