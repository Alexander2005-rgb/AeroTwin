import torch
import torch.nn as nn


class HeatPINN(nn.Module):

    def __init__(self, dim=3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(dim + 1, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 1)
        )

    def forward(self, coordinates):

        # Normalise inputs from [0, 1] to [-1, 1]
        coordinates = 2 * coordinates - 1

        return self.network(coordinates)