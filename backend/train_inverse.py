import os

os.environ["DDE_BACKEND"] = "pytorch"

import argparse
import json
from pathlib import Path

import deepxde as dde
import numpy as np
import torch
import matplotlib.pyplot as plt

from models.inverse_pinn import build_inverse_pinn

from sampling.collocation import CollocationSampler

from physics.material import (
    physical_alpha,
    alpha_to_conductivity,
    T_SCALE
)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--noise",
    type=float,
    default=0.01
)

parser.add_argument(
    "--iterations",
    type=int,
    default=10000
)

parser.add_argument(
    "--initial-alpha",
    type=float,
    default=0.02
)

parser.add_argument(
    "--seed",
    type=int,
    default=42
)

parser.add_argument(
    "--smoke",
    action="store_true"
)

args = parser.parse_args()

if args.initial_alpha <= 0:
    raise ValueError("Initial alpha must be positive")

dde.config.set_random_seed(args.seed)

ROOT = Path(__file__).resolve().parent

dataset = np.load(
    ROOT.parent
    / "datasets"
    / "sensors"
    / f"sensors_noise_{args.noise:g}.npz"
)

sampler = CollocationSampler(
    dim=3,
    seed=args.seed
)

points = sampler.generate(
    n_domain=512 if args.smoke else 4096,
    n_boundary=256 if args.smoke else 1024,
    n_initial=256 if args.smoke else 1024
)

model, log_alpha = build_inverse_pinn(
    points,
    dataset["X_train"],
    dataset["T_train"],
    initial_alpha=args.initial_alpha
)


class ParameterTracker(dde.callbacks.Callback):

    def __init__(self):

        super().__init__()

        self.steps = []
        self.values = []

    def on_epoch_end(self):

        step = self.model.train_state.step

        if step % 100 == 0:

            value = torch.exp(
                log_alpha
            ).detach().cpu().item()

            self.steps.append(step)
            self.values.append(value)

            print(
                f"Step {step}: "
                f"alpha = {value:.8f}"
            )


tracker = ParameterTracker()

history, state = model.train(
    iterations=args.iterations,
    callbacks=[tracker],
    display_every=500
)

# Discover material properties
discovered_alpha = torch.exp(
    log_alpha
).detach().cpu().item()

discovered_physical_alpha = physical_alpha(
    discovered_alpha
)

discovered_k = alpha_to_conductivity(
    discovered_physical_alpha
)

# Reference values are used only for evaluation
true_k = float(dataset["true_k"])

true_alpha = float(dataset["true_alpha"])

parameter_error = (
    abs(discovered_k - true_k)
    / true_k * 100
)

# Validate on completely separate sensors
predicted = model.predict(
    dataset["X_test"]
)

actual = dataset["T_exact"]

error_kelvin = (
    predicted - actual
) * T_SCALE

# Independent physics validation
X_physics = CollocationSampler(
    dim=3,
    seed=args.seed + 100
).interior(5000)

from physics.physics_loss import make_heat_pde

pde = make_heat_pde(discovered_alpha)

residual = np.concatenate([
    model.predict(
        X_physics[i:i+256],
        operator=pde
    )
    for i in range(0, len(X_physics), 256)
])

metrics = {
    "true_conductivity": true_k,
    "discovered_conductivity": discovered_k,
    "conductivity_error_percent": parameter_error,
    "true_alpha": true_alpha,
    "discovered_alpha": discovered_alpha,
    "physical_diffusivity": discovered_physical_alpha,
    "sensor_mae_kelvin": float(
        np.mean(np.abs(error_kelvin))
    ),
    "sensor_rmse_kelvin": float(
        np.sqrt(np.mean(error_kelvin**2))
    ),
    "pde_residual_rmse": float(
        np.sqrt(np.mean(residual**2))
    ),
    "noise": args.noise,
    "seed": args.seed
}

run_name = (
    f"inverse_noise_{args.noise:g}"
    f"_seed_{args.seed}"
    f"_init_{args.initial_alpha:g}"
)

if args.smoke:
    run_name += "_smoke"

output = ROOT / "results" / "inverse" / run_name

output.mkdir(parents=True, exist_ok=True)

checkpoint_dir = ROOT / "checkpoints"

checkpoint_dir.mkdir(exist_ok=True)

torch.save(
    {
        "model_state": model.net.state_dict(),
        "dim": 3,
        "width": 64,
        "depth": 4,
        "alpha": discovered_alpha,
        "conductivity": discovered_k
    },
    checkpoint_dir / f"{run_name}.pth"
)

with open(output / "metrics.json", "w") as f:

    json.dump(
        metrics,
        f,
        indent=4,
        allow_nan=False
    )

np.savez_compressed(
    output / "parameter_history.npz",
    steps=tracker.steps,
    alpha=tracker.values
)

plt.figure(figsize=(9, 5))

plt.plot(
    tracker.steps,
    tracker.values,
    label="Discovered diffusivity"
)

plt.axhline(
    true_alpha,
    color="red",
    linestyle="--",
    label="Reference diffusivity"
)

plt.xlabel("Training iteration")
plt.ylabel("Dimensionless diffusivity")
plt.title("AeroTwin - Inverse Parameter Discovery")
plt.legend()
plt.grid(True)

plt.savefig(
    output / "parameter_convergence.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print(json.dumps(metrics, indent=4))

print("Inverse training completed.")
print("Checkpoint:", checkpoint_dir / f"{run_name}.pth")