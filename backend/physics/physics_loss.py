import numpy as np
import torch


def gradient(output, inputs):

    return torch.autograd.grad(
        outputs=output,
        inputs=inputs,
        grad_outputs=torch.ones_like(output),
        create_graph=True,
        retain_graph=True
    )[0]


def heat_derivatives(inputs, temperature):

    dim = inputs.shape[1] - 1

    # First-order derivatives
    first = gradient(
        temperature, inputs
    )

    # Temporal derivative
    T_t = first[:, -1:]

    second = []

    # Spatial second-order derivatives
    for i in range(dim):

        derivative = gradient(
            first[:, i:i + 1],
            inputs
        )[:, i:i + 1]

        second.append(derivative)

    laplacian = torch.stack(
        second, dim=0
    ).sum(dim=0)

    return {
        "T_t": T_t,
        "spatial_second": second,
        "laplacian": laplacian
    }


def make_heat_pde(alpha=0.1):

    def pde(inputs, temperature):

        derivatives = heat_derivatives(
            inputs, temperature
        )

        residual = (
            derivatives["T_t"]
            - alpha * derivatives["laplacian"]
        )

        return residual

    return pde


def physics_mse(target, prediction):

    return torch.mean(
        (prediction - target) ** 2
    )


def initial_temperature(X):

    spatial = X[:, :-1]

    return np.prod(
        np.sin(np.pi * spatial),
        axis=1,
        keepdims=True
    ).astype(np.float32)


def exact_solution(X, alpha=0.1):

    dim = X.shape[1] - 1

    spatial_term = initial_temperature(X)

    time_term = np.exp(
        -dim * alpha * np.pi**2 * X[:, -1:]
    )

    return (
        spatial_term * time_term
    ).astype(np.float32)