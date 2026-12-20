import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from physics_audit import load_model, predict

from physics.material import (
    TIME_MAX,
    T_REF,
    T_SCALE,
    denormalise_temperature
)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--checkpoint",
    default=(
        "checkpoints/"
        "inverse_noise_0.01_seed_42_init_0.02.pth"
    )
)

parser.add_argument(
    "--resolution",
    type=int,
    default=17
)

parser.add_argument(
    "--frames",
    type=int,
    default=51
)

args = parser.parse_args()

if args.resolution < 2 or args.frames < 2:
    raise ValueError("Invalid resolution or frame count")

ROOT = Path(__file__).resolve().parent

model, config = load_model(
    ROOT / args.checkpoint
)

N = args.resolution

axis = np.linspace(0, 1, N)

X, Y, Z = np.meshgrid(
    axis,
    axis,
    axis,
    indexing="ij"
)

spatial = np.column_stack([
    X.ravel(),
    Y.ravel(),
    Z.ravel()
])

times = np.linspace(
    0,
    TIME_MAX,
    args.frames
)

frames = []

for seconds in times:

    coordinates = np.column_stack([
        spatial,
        np.full(
            len(spatial),
            seconds / TIME_MAX
        )
    ])

    temperature = predict(
        model,
        coordinates,
        batch_size=2048
    ).ravel()

    temperature = denormalise_temperature(
        temperature
    )

    if not np.isfinite(temperature).all():
        raise ValueError("Invalid temperature prediction")

    frames.append({
        "time": float(seconds),
        "min": float(temperature.min()),
        "max": float(temperature.max()),
        "values": np.round(
            temperature, 4
        ).tolist()
    })

    print(
        f"Generated frame: {seconds:.2f}s"
    )

series = {
    "resolution": N,
    "duration": TIME_MAX,
    "units": "Kelvin",
    "domain": "unit_cube",
    "ordering": "x_y_z_z_fastest",
    "scaleMin": T_REF,
    "scaleMax": T_REF + T_SCALE,
    "conductivity": config["conductivity"],
    "diffusivity": config["alpha"],
    "frames": frames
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

with open(output / "thermal_series.json", "w") as f:

    json.dump(
        series,
        f,
        separators=(",", ":"),
        allow_nan=False
    )

run_name = Path(args.checkpoint).stem

metrics_path = (
    ROOT
    / "results"
    / "inverse"
    / run_name
    / "metrics.json"
)

shutil.copyfile(
    metrics_path,
    output / "inverse_metrics.json"
)

print("Time-series export completed.")
print("Total frames:", len(frames))
print("Grid points per frame:", N**3)