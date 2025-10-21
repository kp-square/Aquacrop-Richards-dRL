import random
import numpy as np
import torch
import torch.nn as nn

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)


def init_weights(conv: nn.Conv1d):
    nn.init.kaiming_normal_(conv.weight, nonlinearity='relu')
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)

class TCNConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, dilation, use_weight_norm):
        super().__init__()
        self.padding = padding
        conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=0, dilation=dilation)
        init_weights(conv)

        if use_weight_norm:
            self.conv = nn.utils.weight_norm(conv)
        else:
            self.conv = conv

    def forward(self, x):
        # left padding only for TCN
        x = nn.functional.pad(x, (self.padding, 0))
        return self.conv(x)


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout=0.0, use_weight_norm=True):
        super().__init__()
        padding = (kernel_size - 1) * dilation  # causal padding
        self.conv1 = TCNConv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation,
                               use_weight_norm=use_weight_norm)
        self.conv2 = TCNConv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation,
                               use_weight_norm=use_weight_norm)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        self.downsample = None
        if in_channels != out_channels:
            down = nn.Conv1d(in_channels, out_channels, 1)
            init_weights(down)
            self.downsample = nn.utils.weight_norm(down) if use_weight_norm else down


    def forward(self, x):
        # x: (batch, channels, seq_len)
        out = self.conv1(x)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.relu(out)
        out = self.dropout(out)

        res = x if self.downsample is None else self.downsample(x)
        return torch.relu(out + res)


class TCNEncoder(nn.Module):
    def __init__(self, in_channels, channels_list, kernel_size=3, dropout=0.1, use_last_step=True):
        super().__init__()
        layers = []
        for i, out_ch in enumerate(channels_list):
            in_ch = in_channels if i == 0 else channels_list[i-1]
            dilation = 2 ** i
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size, dilation, dropout))
        self.net = nn.Sequential(*layers)
        self.use_last_step = use_last_step

    def forward(self, x):

        x = x.permute(0, 2, 1).contiguous()  # (batch, channels, seq_len)
        out = self.net(x)  # (batch, channels, seq_len)
        if self.use_last_step:
            return out[:, :, -1]  # final time step (batch, channels)
        else:
            return out


class DynamicsModel(nn.Module):
    def __init__(self,
                 weather_feat_dim,   # F
                 weather_seq_len,    # L (not strictly needed here, kept for clarity)
                 state_dim=8,
                 tcn_channels=[64, 64, 64],  # final will be 64
                 tcn_kernel=3,
                 tcn_dropout=0.1,
                 mlp_hidden=128,
                 latent_size=64,
                 out_state_dim=8,
                 use_residual_delta=True):

        super().__init__()
        assert tcn_channels[-1] == latent_size, "Make last TCN channel equal to desired latent_size (64)."

        self.tcn = TCNEncoder(in_channels=weather_feat_dim,
                              channels_list=tcn_channels,
                              kernel_size=tcn_kernel,
                              dropout=tcn_dropout,
                              use_last_step=True)

        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_hidden, latent_size),
            nn.ReLU()
        )

        self.combination_mlp = nn.Sequential(
            nn.Linear(latent_size * 2 + 1, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_hidden, out_state_dim)
        )

        self.done_head = nn.Sequential(
            nn.Linear(latent_size * 2 + 1, 1),
            nn.Sigmoid()
        )

        self.reward_head = nn.Sequential(
            nn.Linear(latent_size * 2 + 1, 1)
        )

        self.use_residual_delta = use_residual_delta

    def forward(self, state_vec, weather_seq, action):
        z_weather = self.tcn(weather_seq)  # (batch, latent_size)
        z_state = self.state_mlp(state_vec)  # (batch, latent_size)
        z = torch.cat([z_weather, action, z_state], dim=1)

        delta = self.combination_mlp(z)  # (batch, out_state_dim)
        done = self.done_head(z)
        reward = self.reward_head(z)

        if self.use_residual_delta:
            next_state = state_vec + delta  # residual formulation
        else:
            next_state = delta

        return next_state, done, reward, dict(z_weather=z_weather, z_state=z_state, delta=delta)
