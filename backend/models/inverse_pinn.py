import os

os.environ["DDE_BACKEND"] = "pytorch"

import deepxde as dde
import numpy as np
import torch

from physics.physics_loss import (
    heat_derivatives,
    initial_temperature
)


def build_inverse_pinn(
    points,
    X_sensor,
    T_sensor,
    initial_alpha=0.02,
    learning_rate=1e-3
):

    # Unknown trainable physical parameter
    log_alpha = dde.Variable(
        float(np.log(initial_alpha))
    )

    def inverse_pde(inputs, temperature):

        derivatives = heat_derivatives(
            inputs,
            temperature
        )

        alpha = torch.exp(log_alpha)

        return (
            derivatives["T_t"]
            - alpha * derivatives["laplacian"]
        )

    geometry = dde.geometry.Cuboid(
        [0, 0, 0],
        [1, 1, 1]
    )

    time_domain = dde.geometry.TimeDomain(
        0, 1
    )

    geometry_time = dde.geometry.GeometryXTime(
        geometry,
        time_domain
    )

    X_b = points["boundary"]

    bc = dde.icbc.PointSetBC(
        X_b,
        np.zeros(
            (len(X_b), 1),
            dtype=np.float32
        )
    )

    X_i = points["initial"]

    ic = dde.icbc.PointSetBC(
        X_i,
        initial_temperature(X_i)
    )

    sensor_bc = dde.icbc.PointSetBC(
        X_sensor,
        T_sensor
    )

    data = dde.data.TimePDE(
        geometry_time,
        inverse_pde,
        [bc, ic, sensor_bc],
        num_domain=0,
        num_boundary=0,
        num_initial=0,
        anchors=points["interior"]
    )

    network = dde.nn.FNN(
        [4, 64, 64, 64, 64, 1],
        "tanh",
        "Glorot normal"
    )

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
        loss="MSE",
        loss_weights=[
            1.0,    # Physics
            10.0,   # Boundary
            10.0,   # Initial
            20.0    # Sensor
        ],
        external_trainable_variables=[
            log_alpha
        ]
    )

    return model, log_alpha