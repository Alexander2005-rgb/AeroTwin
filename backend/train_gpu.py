import argparse
import json
import math
import time
from pathlib import Path

import torch

from models.gpu_pinn import GPUPINN, heat_residual

from optimisation.device import (
    get_device,
    hardware_information,
    synchronise
)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--points",
    type=int,
    default=1000000
)

parser.add_argument(
    "--batch-size",
    type=int,
    default=2048
)

parser.add_argument(
    "--epochs",
    type=int,
    default=10
)

parser.add_argument(
    "--checkpoint",
    default=(
        "checkpoints/"
        "inverse_noise_0.01_seed_42_init_0.02.pth"
    )
)

args = parser.parse_args()

if min(args.points, args.batch_size, args.epochs) <= 0:
    raise ValueError("Training arguments must be positive")

torch.manual_seed(42)

ROOT = Path(__file__).resolve().parent

device = get_device()

checkpoint = torch.load(
    ROOT / args.checkpoint,
    map_location="cpu",
    weights_only=True
)

alpha = float(checkpoint["alpha"])

model = GPUPINN(
    width=checkpoint["width"],
    depth=checkpoint["depth"]
)

# Transfer the trained DeepXDE network weights
linear_layers = [
    layer for layer in model.network
    if isinstance(layer, torch.nn.Linear)
]

with torch.no_grad():

    for i, layer in enumerate(linear_layers):

        layer.weight.copy_(
            checkpoint["model_state"][f"linears.{i}.weight"]
        )

        layer.bias.copy_(
            checkpoint["model_state"][f"linears.{i}.bias"]
        )

model = model.to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-4
)

history = []

steps = math.ceil(
    args.points / args.batch_size
)

if device.type == "cuda":

    torch.cuda.reset_peak_memory_stats(device)

print("Training device:", device)
print("Diffusivity:", alpha)
print("Batches per epoch:", steps)


for epoch in range(args.epochs):

    model.train()

    synchronise(device)

    start = time.perf_counter()

    total_loss = 0.0

    for step in range(steps):

        batch_size = min(
            args.batch_size,
            args.points - step * args.batch_size
        )

        # Interior collocation coordinates
        X = torch.rand(
            batch_size,
            4,
            device=device
        )

        # Boundary coordinates
        X_boundary = torch.rand(
            256,
            4,
            device=device
        )

        axes = torch.randint(
            0, 3, (256,),
            device=device
        )

        sides = torch.randint(
            0, 2, (256,),
            device=device
        ).float()

        X_boundary[
            torch.arange(256, device=device),
            axes
        ] = sides

        # Initial condition coordinates
        X_initial = torch.rand(
            256,
            4,
            device=device
        )

        X_initial[:, 3] = 0

        T_initial = torch.sin(
            torch.pi * X_initial[:, :3]
        ).prod(dim=1, keepdim=True)

        optimizer.zero_grad(set_to_none=True)

        residual = heat_residual(
            model,
            X,
            alpha
        )

        loss_pde = residual.square().mean()

        loss_bc = model(
            X_boundary
        ).square().mean()

        loss_ic = (
            model(X_initial) - T_initial
        ).square().mean()

        loss = (
            loss_pde
            + 10 * loss_bc
            + 10 * loss_ic
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.detach().item()

    synchronise(device)

    elapsed = time.perf_counter() - start

    record = {
        "epoch": epoch + 1,
        "loss": total_loss / steps,
        "seconds": elapsed,
        "points_per_second":
            args.points / elapsed
    }

    if device.type == "cuda":

        record["peak_vram_mb"] = (
            torch.cuda.max_memory_allocated(device)
            / 1024**2
        )

    history.append(record)

    print(record)


output = ROOT / "checkpoints"

output.mkdir(exist_ok=True)

torch.save(
    {
        "model_state": model.state_dict(),
        "width": checkpoint["width"],
        "depth": checkpoint["depth"],
        "alpha": alpha,
        "conductivity": checkpoint["conductivity"]
    },
    output / "gpu_pinn.pth"
)

results = ROOT / "results" / "benchmarks"

results.mkdir(
    parents=True,
    exist_ok=True
)

with open(results / "gpu_training.json", "w") as f:

    json.dump(
        {
            "hardware": hardware_information(),
            "history": history
        },
        f,
        indent=4,
        allow_nan=False
    )

print("GPU training completed.")