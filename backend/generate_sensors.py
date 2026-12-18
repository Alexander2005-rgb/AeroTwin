import argparse
from pathlib import Path

import numpy as np

from physics.material import (
    conductivity_to_alpha,
    normalise_alpha,
    denormalise_temperature,
    T_REF,
    T_SCALE
)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--noise",
    type=float,
    default=0.01
)

parser.add_argument(
    "--seed",
    type=int,
    default=42
)

args = parser.parse_args()

if args.noise < 0:
    raise ValueError("Noise must be non-negative")

rng = np.random.default_rng(args.seed)

# Hidden reference parameter
TRUE_K = 11.4

alpha = conductivity_to_alpha(TRUE_K)

alpha_star = normalise_alpha(alpha)

# Generate 20 fixed sensor positions
positions = rng.uniform(
    0.15,
    0.85,
    size=(20, 3)
)

times = np.linspace(0, 1, 51)


def generate_readings(sensor_positions):

    X = np.column_stack([
        np.repeat(
            sensor_positions,
            len(times),
            axis=0
        ),
        np.tile(
            times,
            len(sensor_positions)
        )
    ])

    exact = (
        np.sin(
            np.pi * X[:, :3]
        ).prod(axis=1, keepdims=True)
        *
        np.exp(
            -3 * alpha_star
            * np.pi**2 * X[:, 3:]
        )
    )

    temperature_kelvin = (
        denormalise_temperature(exact)
    )

    noise = rng.normal(
        0,
        args.noise * T_SCALE,
        size=exact.shape
    )

    measured_kelvin = (
        temperature_kelvin + noise
    )

    measured = (
        measured_kelvin - T_REF
    ) / T_SCALE

    return (
        X.astype(np.float32),
        measured.astype(np.float32),
        exact.astype(np.float32)
    )


X_train, T_train, _ = generate_readings(
    positions[:16]
)

X_test, T_test, T_exact = generate_readings(
    positions[16:]
)

ROOT = Path(__file__).resolve().parent.parent

output = ROOT / "datasets" / "sensors"

output.mkdir(parents=True, exist_ok=True)

name = f"sensors_noise_{args.noise:g}"

np.savez_compressed(
    output / f"{name}.npz",
    X_train=X_train,
    T_train=T_train,
    X_test=X_test,
    T_test=T_test,
    T_exact=T_exact,
    true_k=TRUE_K,
    true_alpha=alpha_star,
    noise=args.noise
)

np.savetxt(
    output / f"{name}_train.csv",
    np.column_stack([
        X_train[:, :3],
        X_train[:, 3] * 10,
        denormalise_temperature(T_train)
    ]),
    delimiter=",",
    header="x_normalised,y_normalised,z_normalised,time_seconds,temperature_kelvin",
    comments=""
)

print("Sensor dataset generated")
print("Training readings:", len(X_train))
print("Validation readings:", len(X_test))
print("Noise standard deviation:", args.noise * T_SCALE, "K")
print("Output:", output)