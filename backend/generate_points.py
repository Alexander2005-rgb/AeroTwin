import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sampling.collocation import CollocationSampler


parser = argparse.ArgumentParser()

parser.add_argument(
    "--dim", type=int,
    choices=[2, 3], default=3
)

parser.add_argument(
    "--n-domain", type=int, default=4096
)

parser.add_argument(
    "--n-boundary", type=int, default=1024
)

parser.add_argument(
    "--n-initial", type=int, default=1024
)

parser.add_argument(
    "--method", choices=["random", "lhs"],
    default="random"
)

parser.add_argument(
    "--seed", type=int, default=42
)

args = parser.parse_args()

sampler = CollocationSampler(
    dim=args.dim,
    seed=args.seed
)

points = sampler.generate(
    n_domain=args.n_domain,
    n_boundary=args.n_boundary,
    n_initial=args.n_initial,
    method=args.method
)

root = Path(__file__).resolve().parent.parent

output_dir = root / "datasets" / "collocation"
output_dir.mkdir(parents=True, exist_ok=True)

stem = f"points_{args.dim}d_{args.method}"

np.savez_compressed(
    output_dir / f"{stem}.npz",
    **points,
    dim=args.dim,
    seed=args.seed,
    method=args.method
)

for name, values in points.items():

    print(
        f"{name}: {values.shape}"
    )

    columns = (
        ["x", "y", "z", "t"]
        if args.dim == 3
        else ["x", "y", "t"]
    )

    np.savetxt(
        output_dir / f"{stem}_{name}.csv",
        values,
        delimiter=",",
        header=",".join(columns),
        comments=""
    )


fig = plt.figure(figsize=(10, 8))

ax = fig.add_subplot(
    111,
    projection="3d" if args.dim == 3 else None
)

for name, color in [
    ("interior", "royalblue"),
    ("boundary", "orange"),
    ("initial", "green")
]:

    X = points[name]

    if args.dim == 3:

        ax.scatter(
            X[:, 0],
            X[:, 1],
            X[:, 2],
            s=3,
            alpha=0.4,
            c=color,
            label=name
        )

    else:

        ax.scatter(
            X[:, 0],
            X[:, 1],
            s=3,
            alpha=0.4,
            c=color,
            label=name
        )

ax.set_xlabel("x")
ax.set_ylabel("y")

if args.dim == 3:
    ax.set_zlabel("z")

ax.set_title(
    f"{args.dim}D Collocation Points "
    f"({args.method})"
)

ax.legend()

plt.savefig(
    output_dir / f"{stem}.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("Collocation dataset saved:", output_dir)