import argparse

import torch
import matplotlib.pyplot as plt

from models.pinn import HeatPINN
from physics.heat_equation import analytical_solution


parser = argparse.ArgumentParser()
parser.add_argument("--dim", type=int, choices=[2, 3], default=3)
parser.add_argument("--time", type=float, default=0.2)

args = parser.parse_args()

checkpoint = torch.load(
    f"checkpoints/heat_pinn_{args.dim}d.pth",
    map_location="cpu",
    weights_only=True
)

model = HeatPINN(dim=checkpoint["dim"])

model.load_state_dict(
    checkpoint["model_state"]
)

model.eval()

axis = torch.linspace(0, 1, 100)

X, Y = torch.meshgrid(
    axis, axis, indexing="ij"
)

x = X.reshape(-1)
y = Y.reshape(-1)
t = torch.full_like(x, args.time)

if args.dim == 3:

    z = torch.full_like(x, 0.5)

    coordinates = torch.stack(
        [x, y, z, t], dim=1
    )

else:

    coordinates = torch.stack(
        [x, y, t], dim=1
    )


with torch.no_grad():

    predicted = model(
        coordinates
    ).reshape(100, 100)

    actual = analytical_solution(
        coordinates,
        checkpoint["alpha"]
    ).reshape(100, 100)

    error = torch.abs(predicted - actual)


fig, axes = plt.subplots(
    1, 3, figsize=(15, 4)
)

for ax, values, title in zip(
    axes,
    [predicted, actual, error],
    ["PINN Prediction", "Exact Solution", "Absolute Error"]
):

    image = ax.imshow(
        values.numpy().T,
        origin="lower",
        extent=[0, 1, 0, 1],
        cmap="inferno",
        vmin=0,
        vmax=1 if title != "Absolute Error" else None
    )

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    fig.colorbar(image, ax=ax)

plt.tight_layout()

plt.savefig(
    f"results/temperature_{args.dim}d.png",
    dpi=150
)

plt.show()