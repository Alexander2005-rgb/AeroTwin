import os

os.environ["DDE_BACKEND"] = "pytorch"

import argparse
import json
from pathlib import Path

import deepxde as dde
import numpy as np
import torch
import matplotlib.pyplot as plt

from models.deepxde_pinn import build_pinn

from sampling.collocation import CollocationSampler

from physics.physics_loss import exact_solution
from physics.physics_loss import initial_temperature


parser = argparse.ArgumentParser()

parser.add_argument(
    "--dim", type=int,
    choices=[2, 3], default=3
)

parser.add_argument(
    "--iterations", type=int, default=5000
)

parser.add_argument(
    "--method", choices=["random", "lhs"],
    default="random"
)

parser.add_argument(
    "--smoke", action="store_true"
)
parser.add_argument(
    "--holdout",
    action="store_true"
)

args = parser.parse_args()

DIM = args.dim
ALPHA = 0.1

dde.config.set_random_seed(42)
dde.config.set_default_float("float32")

print("Backend:", dde.backend.backend_name)
print("CUDA:", torch.cuda.is_available())

root = Path(__file__).resolve().parent

dataset_path = (
    root.parent
    / "datasets"
    / "collocation"
    / f"points_{DIM}d_{args.method}.npz"
)

if not dataset_path.exists():

    raise FileNotFoundError(
        f"Generate collocation points first: "
        f"{dataset_path}"
    )

with np.load(dataset_path) as dataset:

    points = {
        name: dataset[name]
        for name in [
            "interior",
            "boundary",
            "initial"
        ]
    }

    training_seed = int(dataset["seed"])

if args.smoke:

    points = {
        name: values[:256]
        for name, values in points.items()
    }


# NEW: Exclude the central space-time region
if args.holdout:

    X = points["interior"]

    excluded = np.all(
        (X >= 0.25) & (X <= 0.75),
        axis=1
    )

    points["interior"] = X[~excluded]

    print(
        "Excluded PDE points:",
        int(excluded.sum())
    )

    print(
        "Remaining PDE points:",
        len(points["interior"])
    )


# Build PINN after excluding points
model, pde = build_pinn(
    points=points,
    dim=DIM,
    alpha=ALPHA,
    width=64,
    depth=4
)

print(
    "Model device:",
    next(model.net.parameters()).device
)

# Train the PINN
history, state = model.train(
    iterations=args.iterations,
    display_every=100
)


# Independent validation
sampler = CollocationSampler(
    dim=DIM,
    seed=training_seed + 1
)

X_test = sampler.interior(5000)

X_boundary = sampler.boundary(1000)

X_initial = sampler.initial(1000)


def predict_batched(X, operator=None):

    return np.concatenate(
        [
            model.predict(
                X[i:i + 512],
                operator=operator
            )
            for i in range(0, len(X), 512)
        ],
        axis=0
    )


predicted = predict_batched(X_test)

actual = exact_solution(
    X_test, ALPHA
)

error = predicted - actual

residual = predict_batched(
    X_test, operator=pde
)

boundary_error = predict_batched(
    X_boundary
)

initial_error = (
    predict_batched(X_initial)
    - initial_temperature(X_initial)
)

metrics = {
    "mae": float(
        np.mean(np.abs(error))
    ),
    "rmse": float(
        np.sqrt(np.mean(error**2))
    ),
    "relative_l2": float(
        np.linalg.norm(error)
        / np.linalg.norm(actual)
    ),
    "pde_residual_rmse": float(
        np.sqrt(np.mean(residual**2))
    ),
    "pde_residual_max": float(
        np.max(np.abs(residual))
    ),
    "boundary_rmse": float(
        np.sqrt(np.mean(boundary_error**2))
    ),
    "initial_rmse": float(
        np.sqrt(np.mean(initial_error**2))
    )
}

print("\nIndependent Validation Results")

for name, value in metrics.items():
    print(f"{name}: {value:.6f}")


# Output directories
# Output directories
run_name = f"week2_{DIM}d_{args.method}"

if args.holdout:
    run_name += "_holdout"

if args.smoke:
    run_name += "_smoke"

results_dir = root / "results" / run_name

checkpoint_dir = root / "checkpoints"

results_dir.mkdir(
    parents=True, exist_ok=True
)

checkpoint_dir.mkdir(
    parents=True, exist_ok=True
)

# Save trained neural network
torch.save(
    {
        "model_state": model.net.state_dict(),
        "dim": DIM,
        "alpha": ALPHA,
        "width": 64,
        "depth": 4
    },
    checkpoint_dir / f"{run_name}.pth"
)

# Save validation metrics
with open(
    results_dir / "metrics.json", "w"
) as file:

    json.dump(
        metrics, file, indent=4
    )

# Save independent predictions and residuals
np.savez_compressed(
    results_dir / "validation.npz",
    coordinates=X_test,
    predicted=predicted,
    actual=actual,
    residual=residual
)

# Save training history
losses = np.asarray(history.loss_train)

steps = np.asarray(history.steps)

np.savez_compressed(
    results_dir / "loss_history.npz",
    steps=steps,
    losses=losses
)

labels = [
    "Physics",
    "Weighted boundary",
    "Weighted initial"
]

for i, label in enumerate(labels):

    plt.semilogy(
        steps,
        losses[:, i],
        label=label
    )

plt.semilogy(
    steps,
    losses.sum(axis=1),
    label="Total"
)

plt.xlabel("Training iteration")
plt.ylabel("Loss")
plt.title(f"AeroTwin - {DIM}D DeepXDE PINN")
plt.legend()
plt.grid(True)

plt.savefig(
    results_dir / "training_loss.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("\nTraining and validation completed.")