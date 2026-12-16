import os

os.environ["DDE_BACKEND"] = "pytorch"

import argparse
import json
from pathlib import Path

import deepxde as dde
import numpy as np
import torch
import matplotlib.pyplot as plt

from physics.physics_loss import make_heat_pde
from sampling.collocation import CollocationSampler


ROOT = Path(__file__).resolve().parent


def load_model(checkpoint_path):

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    dim = checkpoint["dim"]

    dde.config.set_default_float("float64")
    torch.set_default_device("cpu")

    network = dde.nn.FNN(
        [dim + 1]
        + [checkpoint["width"]] * checkpoint["depth"]
        + [1],
        "tanh",
        "Glorot normal"
    )

    network.apply_feature_transform(
        lambda X: 2 * X - 1
    )

    network = network.cpu().double()

    network.load_state_dict(
        checkpoint["model_state"]
    )

    network.eval()

    return network, checkpoint


def exact_temperature(X, alpha):

    dim = X.shape[1] - 1

    return (
        np.sin(
            np.pi * X[:, :-1]
        ).prod(axis=1, keepdims=True)
        *
        np.exp(
            -dim * alpha * np.pi**2 * X[:, -1:]
        )
    )


def predict(model, X, batch_size=512):

    predictions = []

    with torch.no_grad():

        for i in range(0, len(X), batch_size):

            coordinates = torch.tensor(
                X[i:i + batch_size],
                dtype=torch.float64,
                device="cpu"
            )

            values = model(coordinates)

            predictions.append(
                values.cpu().numpy()
            )

    return np.concatenate(predictions)


def calculate_residual(
    model, X, alpha, batch_size=512
):

    pde = make_heat_pde(alpha)

    residuals = []

    for i in range(0, len(X), batch_size):

        coordinates = torch.tensor(
            X[i:i + batch_size],
            dtype=torch.float64,
            device="cpu",
            requires_grad=True
        )

        temperature = model(coordinates)

        residual = pde(
            coordinates,
            temperature
        )

        residuals.append(
            residual.detach().cpu().numpy()
        )

    return np.concatenate(residuals)


def statistics(error):

    error = np.asarray(error)

    if not np.isfinite(error).all():
        raise ValueError("Non-finite audit results")

    absolute = np.abs(error)

    return {
        "mae": float(np.mean(absolute)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "maximum": float(np.max(absolute)),
        "p95": float(np.percentile(absolute, 95)),
        "p99": float(np.percentile(absolute, 99))
    }


def audit_region(model, X, alpha):

    predicted = predict(model, X)

    actual = exact_temperature(X, alpha)

    residual = calculate_residual(
        model, X, alpha
    )

    error = predicted - actual

    results = {
        "samples": len(X),
        "temperature_error": statistics(error),
        "physics_residual": statistics(residual),
        "relative_l2": float(
            np.linalg.norm(error)
            / np.linalg.norm(actual)
        ),
        "minimum_prediction": float(predicted.min()),
        "maximum_prediction": float(predicted.max())
    }

    return results, predicted, actual, residual


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/week2_3d_random_holdout.pth"
    )

    parser.add_argument(
        "--n-test",
        type=int,
        default=20000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20261216
    )

    args = parser.parse_args()

    model, config = load_model(
        ROOT / args.checkpoint
    )

    dim = config["dim"]
    alpha = config["alpha"]

    sampler = CollocationSampler(
        dim=dim,
        seed=args.seed
    )

    # Independent points across the complete domain
    X_global = sampler.interior(args.n_test)

    # Independent points inside the excluded region
    rng = np.random.default_rng(args.seed + 1)

    X_holdout = rng.uniform(
        0.25,
        0.75,
        size=(5000, dim + 1)
    )

    # Boundary and initial condition tests
    X_boundary = sampler.boundary(5000)

    X_initial = sampler.initial(5000)

    print("Starting global physics audit...")

    global_results, predicted, actual, residual = (
        audit_region(model, X_global, alpha)
    )

    print("Starting holdout region audit...")

    holdout_results, _, _, _ = audit_region(
        model,
        X_holdout,
        alpha
    )

    boundary_error = predict(
        model, X_boundary
    )

    initial_error = (
        predict(model, X_initial)
        - exact_temperature(X_initial, alpha)
    )

    report = {
        "checkpoint": args.checkpoint,
        "dimension": dim,
        "diffusivity": alpha,
        "audit_seed": args.seed,
        "global": global_results,
        "central_region": holdout_results,
        "boundary_error": statistics(boundary_error),
        "initial_error": statistics(initial_error)
    }

    output = (
        ROOT
        / "results"
        / "physics_audit"
        / Path(args.checkpoint).stem
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output / "audit_report.json", "w") as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    np.savez_compressed(
        output / "audit_predictions.npz",
        coordinates=X_global,
        predicted=predicted,
        actual=actual,
        residual=residual
    )

    # Prediction versus analytical reference
    plt.figure(figsize=(7, 6))

    plt.scatter(
        actual.ravel(),
        predicted.ravel(),
        s=3,
        alpha=0.4
    )

    plt.plot(
        [0, 1],
        [0, 1],
        "r--",
        label="Perfect prediction"
    )

    plt.xlabel("Analytical temperature")
    plt.ylabel("PINN temperature")
    plt.title("AeroTwin: Prediction Accuracy")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        output / "prediction_comparison.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    # Physics residual distribution
    plt.figure(figsize=(8, 5))

    plt.hist(
        residual.ravel(),
        bins=80
    )

    plt.xlabel("Heat equation residual")
    plt.ylabel("Frequency")
    plt.title("Independent PDE Residual Distribution")

    plt.savefig(
        output / "residual_distribution.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print(json.dumps(report, indent=4))
    print("\nPhysics audit completed.")
    print("Results:", output)


if __name__ == "__main__":
    main()