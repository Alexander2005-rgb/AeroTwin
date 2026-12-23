import torch
import torch.nn as nn


class GPUPINN(nn.Module):

    def __init__(self, width=64, depth=4):

        super().__init__()

        layers = [
            nn.Linear(4, width),
            nn.Tanh()
        ]

        for _ in range(depth - 1):

            layers.extend([
                nn.Linear(width, width),
                nn.Tanh()
            ])

        layers.append(
            nn.Linear(width, 1)
        )

        self.network = nn.Sequential(*layers)

        for layer in self.network:

            if isinstance(layer, nn.Linear):

                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, coordinates):

        coordinates = 2.0 * coordinates - 1.0

        return self.network(coordinates)


def heat_residual(model, X, alpha):

    X = X.detach().requires_grad_(True)

    T = model(X)

    gradients = torch.autograd.grad(
        T,
        X,
        grad_outputs=torch.ones_like(T),
        create_graph=True
    )[0]

    T_t = gradients[:, 3:4]

    laplacian = torch.zeros_like(T_t)

    for axis in range(3):

        first_derivative = gradients[:, axis:axis+1]

        second_derivative = torch.autograd.grad(
            first_derivative,
            X,
            grad_outputs=torch.ones_like(first_derivative),
            create_graph=True
        )[0][:, axis:axis+1]

        laplacian = laplacian + second_derivative

    return T_t - alpha * laplacian