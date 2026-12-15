import math

import pytest
import torch

from physics.physics_loss import make_heat_pde


@pytest.mark.parametrize("dim", [2, 3])
def test_exact_solution_residual(dim):

    alpha = 0.1

    X = torch.rand(
        100,
        dim + 1,
        dtype=torch.float64,
        requires_grad=True
    )

    temperature = (
        torch.sin(
            math.pi * X[:, :-1]
        ).prod(dim=1, keepdim=True)
        *
        torch.exp(
            -dim * alpha * math.pi**2
            * X[:, -1:]
        )
    )

    pde = make_heat_pde(alpha)

    residual = pde(
        X, temperature
    )

    maximum_error = (
        residual.abs().max().item()
    )

    assert maximum_error < 1e-8


def test_physics_backpropagation():

    model = torch.nn.Sequential(
        torch.nn.Linear(4, 16),
        torch.nn.Tanh(),
        torch.nn.Linear(16, 1)
    )

    X = torch.rand(
        100, 4,
        requires_grad=True
    )

    temperature = model(X)

    pde = make_heat_pde(0.1)

    loss = pde(
        X, temperature
    ).square().mean()

    loss.backward()

    gradients = [
        p.grad
        for p in model.parameters()
        if p.grad is not None
    ]

    assert gradients

    assert all(
        torch.isfinite(g).all()
        for g in gradients
    )

    assert any(
        g.abs().sum() > 0
        for g in gradients
    )