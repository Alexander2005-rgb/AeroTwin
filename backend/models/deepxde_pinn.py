import os

os.environ["DDE_BACKEND"] = "pytorch"

import deepxde as dde
import numpy as np

from physics.physics_loss import (
    make_heat_pde,
    initial_temperature,
    physics_mse
)


def build_pinn(
    points,
    dim=3,
    alpha=0.1,
    width=64,
    depth=4,
    learning_rate=1e-3
):

    # Spatial domain
    if dim == 2:

        geometry = dde.geometry.Rectangle(
            [0, 0],
            [1, 1]
        )

    elif dim == 3:

        geometry = dde.geometry.Cuboid(
            [0, 0, 0],
            [1, 1, 1]
        )

    else:
        raise ValueError("Unsupported dimension")

    # Time domain
    time_domain = dde.geometry.TimeDomain(
        0, 1
    )

    geometry_time = dde.geometry.GeometryXTime(
        geometry,
        time_domain
    )

    # Native PyTorch heat PDE
    pde = make_heat_pde(alpha)

    # Use generated boundary coordinates
    X_b = points["boundary"]

    boundary_condition = dde.icbc.PointSetBC(
        X_b,
        np.zeros(
            (len(X_b), 1),
            dtype=np.float32
        ),
        component=0
    )

    # Use generated initial coordinates
    X_i = points["initial"]

    initial_condition = dde.icbc.PointSetBC(
        X_i,
        initial_temperature(X_i),
        component=0
    )

    # Use our generated interior collocation
    # points as fixed PDE anchors
    data = dde.data.TimePDE(
        geometry_time,
        pde,
        [
            boundary_condition,
            initial_condition
        ],
        num_domain=0,
        num_boundary=0,
        num_initial=0,
        anchors=points["interior"]
    )

    # Neural network architecture
    layers = (
        [dim + 1]
        + [width] * depth
        + [1]
    )

    network = dde.nn.FNN(
        layers,
        "tanh",
        "Glorot normal"
    )

    # Scale input coordinates to [-1, 1]
    network.apply_feature_transform(
        lambda X: 2 * X - 1
    )

    model = dde.Model(
        data,
        network
    )

    model.compile(
        "adam",
        lr=learning_rate,
        loss=physics_mse,
        loss_weights=[
            1.0,   # PDE
            10.0,  # Boundary
            10.0   # Initial
        ]
    )

    return model, pde