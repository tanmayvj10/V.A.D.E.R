# dqn_agent.py
import torch
import torch.nn as nn
import random
import numpy as np
from collections import deque


class CNN_QNetwork(nn.Module):
    def __init__(self, num_actions, extra_dim=3):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3),   # input: (3, 5, 5) -> (16, 3, 3)
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3),  # (16, 3, 3) -> (32, 1, 1)
            nn.ReLU()
        )

        conv_out = 32 * 1 * 1  # final conv feature size

        self.fc = nn.Sequential(
            nn.Linear(conv_out + extra_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions)
        )

    def forward(self, grid, extra):
        """
        grid:  (B, 3, 5, 5)
        extra: (B, 3)  [health_norm, x_norm, y_norm]
        """
        x = self.conv(grid)
        x = x.view(x.size(0), -1)
        x = torch.cat([x, extra], dim=1)
        return self.fc(x)


class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, grid, extra, action, reward, next_grid, next_extra, done):
        self.buffer.append((grid, extra, action, reward, next_grid, next_extra, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        grids, extras, actions, rewards, next_grids, next_extras, dones = zip(*batch)

        return (
            np.stack(grids), np.stack(extras),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.stack(next_grids), np.stack(next_extras),
            np.array(dones, dtype=np.float32)
        )

    def __len__(self):
        return len(self.buffer)
