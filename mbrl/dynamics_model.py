import random
import numpy as np
import torch
import torch.nn as nn

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout=0.0, use_weight_norm=True):
        super().__init__()
        padding = (kernel_size - 1) * dilation  # causal padding
        conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        if use_weight_norm:
            self.conv1 = nn.utils.weight_norm(conv1)
            self.conv2 = nn.utils.weight_norm(conv2)
        else:
            self.conv1 = conv1
            self.conv2 = conv2

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        self.downsample = None
        if in_channels != out_channels:
            down = nn.Conv1d(in_channels, out_channels, 1)
            self.downsample = nn.utils.weight_norm(down) if use_weight_norm else down

        self._init_weights()


    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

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
                 state_dim=18,
                 tcn_channels=[64, 64, 64],  # final will be 64
                 tcn_kernel=3,
                 tcn_dropout=0.1,
                 mlp_hidden=128,
                 latent_size=64,
                 out_state_dim=18,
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
            nn.Linear(latent_size * 2, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_hidden, out_state_dim)
        )

        self.use_residual_delta = use_residual_delta

    def forward(self, state_vec, weather_seq):
        z_weather = self.tcn(weather_seq)  # (batch, latent_size)
        z_state = self.state_mlp(state_vec)  # (batch, latent_size)

        z = torch.cat([z_weather, z_state], dim=1)

        delta = self.combination_mlp(z)  # (batch, out_state_dim)

        if self.use_residual_delta:
            next_state = state_vec + delta  # residual formulation
        else:
            next_state = delta

        return next_state, dict(z_weather=z_weather, z_state=z_state, delta=delta)
