import json
import time
from pathlib import Path

import numpy as np

from benchmarks.numerical_solver import (
    solve_heat_equation
)

from optimisation.device import (
    get_device,
    synchronise
)

from optimisation.batch_inference import (
    load_gpu_model,
    batch_predict
)


ROOT = Path(__file__).resolve().parent

device = get_device()

model, checkpoint = load_gpu_model(
    ROOT / "checkpoints" / "gpu_pinn.pth",
    device
)

alpha = checkpoint["alpha"]

resolutions = [
    17,
    33,
    65
]

results = []

final_time = 1.0


for N in resolutions:

    axis = np.linspace(0, 1, N)

    X, Y, Z = np.meshgrid(
        axis,
        axis,
        axis,
        indexing="ij"
    )

    coordinates = np.column_stack([
        X.ravel(),
        Y.ravel(),
        Z.ravel(),
        np.full(X.size, final_time)
    ]).astype(np.float32)

    exact = (
        np.sin(np.pi * X)
        * np.sin(np.pi * Y)
        * np.sin(np.pi * Z)
        * np.exp(
            -3 * alpha * np.pi**2 * final_time
        )
    )

    # Warm-up
    batch_predict(
        model,
        coordinates[:1024],
        device
    )

    solver_times = []
    pinn_times = []

    for _ in range(3):

        start = time.perf_counter()

        numerical, steps = solve_heat_equation(
            N,
            alpha,
            final_time
        )

        solver_times.append(
            time.perf_counter() - start
        )

        synchronise(device)

        start = time.perf_counter()

        predicted = batch_predict(
            model,
            coordinates,
            device
        ).reshape(N, N, N)

        synchronise(device)

        pinn_times.append(
            time.perf_counter() - start
        )

    solver_ms = float(
        np.median(solver_times) * 1000
    )

    pinn_ms = float(
        np.median(pinn_times) * 1000
    )

    record = {
        "resolution": N,
        "points": N**3,
        "solver_steps": steps,
        "solver_ms": solver_ms,
        "pinn_ms": pinn_ms,
        "speedup": solver_ms / pinn_ms,
        "pinn_rmse": float(
            np.sqrt(
                np.mean((predicted - exact)**2)
            )
        ),
        "solver_rmse": float(
            np.sqrt(
                np.mean((numerical - exact)**2)
            )
        )
    }

    results.append(record)

    print(record)


output = (
    ROOT.parent
    / "frontend"
    / "public"
    / "data"
)

output.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    output / "solver_benchmark.json",
    "w"
) as f:

    json.dump(
        {
            "solver": "3D explicit finite difference",
            "pinn_device": str(device),
            "solver_device": "cpu",
            "alpha": alpha,
            "final_time": final_time,
            "repetitions": 3,
            "results": results
        },
        f,
        indent=4,
        allow_nan=False
    )

print("Numerical benchmark completed.")