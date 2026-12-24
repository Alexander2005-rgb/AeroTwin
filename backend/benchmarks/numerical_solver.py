import numpy as np


def solve_heat_equation(
    resolution,
    alpha,
    final_time=1.0
):

    if resolution < 3 or alpha <= 0:
        raise ValueError("Invalid solver configuration")

    N = resolution

    axis = np.linspace(
        0,
        1,
        N,
        dtype=np.float64
    )

    X, Y, Z = np.meshgrid(
        axis,
        axis,
        axis,
        indexing="ij"
    )

    T = (
        np.sin(np.pi * X)
        * np.sin(np.pi * Y)
        * np.sin(np.pi * Z)
    )

    # Enforce zero Dirichlet boundaries
    T[[0, -1], :, :] = 0
    T[:, [0, -1], :] = 0
    T[:, :, [0, -1]] = 0

    dx = 1.0 / (N - 1)

    # Explicit 3D finite-difference stability condition
    dt_max = dx**2 / (6 * alpha)

    steps = max(
        1,
        int(np.ceil(final_time / (0.9 * dt_max)))
    )

    dt = final_time / steps

    r = alpha * dt / dx**2

    next_T = T.copy()

    for _ in range(steps):

        centre = T[1:-1, 1:-1, 1:-1]

        laplacian = (
            T[2:, 1:-1, 1:-1]
            + T[:-2, 1:-1, 1:-1]
            + T[1:-1, 2:, 1:-1]
            + T[1:-1, :-2, 1:-1]
            + T[1:-1, 1:-1, 2:]
            + T[1:-1, 1:-1, :-2]
            - 6 * centre
        )

        next_T[1:-1, 1:-1, 1:-1] = (
            centre + r * laplacian
        )

        T, next_T = next_T, T

    return T, steps