import argparse
import json
from pathlib import Path

import numpy as np

from physics_audit import load_model, predict


parser = argparse.ArgumentParser()

parser.add_argument(
    "--checkpoint",
    default="checkpoints/week2_3d_random_holdout.pth"
)

parser.add_argument(
    "--resolution",
    type=int,
    default=33
)

parser.add_argument(
    "--time",
    type=float,
    default=0.2
)

args = parser.parse_args()

if args.resolution < 2:
    raise ValueError("Resolution must be at least 2")

if not 0 <= args.time <= 1:
    raise ValueError("Time must be between 0 and 1")

ROOT = Path(__file__).resolve().parent

model, config = load_model(
    ROOT / args.checkpoint
)

if config["dim"] != 3:
    raise ValueError("A 3D PINN checkpoint is required")

N = args.resolution

axis = np.linspace(
    0, 1, N,
    dtype=np.float64
)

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
    np.full(X.size, args.time)
])

temperatures = predict(
    model,
    coordinates,
    batch_size=4096
).ravel()

if not np.isfinite(temperatures).all():
    raise ValueError("Non-finite predictions detected")

field = {
    "resolution": N,
    "time": args.time,
    "units": "dimensionless",
    "domain": "unit_cube",
    "checkpoint": args.checkpoint,
    "ordering": "x_y_z_z_fastest",
    "scaleMin": 0.0,
    "scaleMax": 1.0,
    "predictedMin": float(temperatures.min()),
    "predictedMax": float(temperatures.max()),
    "values": temperatures.tolist()
}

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
    output / "thermal_field.json", "w"
) as file:

    json.dump(
        field,
        file,
        separators=(",", ":"),
        allow_nan=False
    )

print("Temperature field exported successfully.")
print("Total coordinates:", len(coordinates))
print("Minimum:", field["predictedMin"])
print("Maximum:", field["predictedMax"])
print("Output:", output / "thermal_field.json")