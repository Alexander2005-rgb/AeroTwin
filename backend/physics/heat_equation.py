import math
import torch


def gradient(output, inputs):

    return torch.autograd.grad(
        outputs=output,
        inputs=inputs,
        grad_outputs=torch.ones_like(output),
        create_graph=True
    )[0]


def heat_residual(model, coordinates, alpha=0.1):

    X = coordinates.detach().clone()
    X.requires_grad_(True)

    # Temperature prediction
    T = model(X)

    # First-order derivatives
    dT = gradient(T, X)

    # Last column represents time
    T_t = dT[:, -1:]

    # Calculate spatial second-order derivatives
    laplacian = 0

    spatial_dimensions = X.shape[1] - 1

    for i in range(spatial_dimensions):

        first_derivative = dT[:, i:i + 1]

        second_derivative = gradient(
            first_derivative, X
        )[:, i:i + 1]

        laplacian = laplacian + second_derivative

    # Heat equation residual
    residual = T_t - alpha * laplacian

    return residual


def analytical_solution(X, alpha=0.1):

    dim = X.shape[1] - 1

    spatial = X[:, :dim]
    time = X[:, -1:]

    spatial_term = torch.sin(
        math.pi * spatial
    ).prod(dim=1, keepdim=True)

    time_term = torch.exp(
        -dim * alpha * math.pi**2 * time
    )

    return spatial_term * time_term