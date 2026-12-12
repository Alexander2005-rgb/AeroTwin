import argparse
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from models.pinn import HeatPINN
from physics.heat_equation import (
    heat_residual,
    analytical_solution
)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--dim",
    type=int,
    choices=[2, 3],
    default=3
)

parser.add_argument(
    "--epochs",
    type=int,
    default=2000
)

args = parser.parse_args()

DIM = args.dim
EPOCHS = args.epochs
ALPHA = 0.1

torch.manual_seed(42)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Device:", DEVICE)
print("Spatial dimensions:", DIM)

model = HeatPINN(dim=DIM).to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

history = {
    "total": [],
    "physics": [],
    "initial": [],
    "boundary": []
}


for epoch in range(EPOCHS):

    model.train()

    # 1. Interior collocation points
    X_f = torch.rand(
        512, DIM + 1, device=DEVICE
    )

    # 2. Initial condition points: t = 0
    X_i = torch.rand(
        256, DIM + 1, device=DEVICE
    )

    X_i[:, -1] = 0

    T_initial = analytical_solution(
        X_i, ALPHA
    )

    # 3. Boundary condition points
    X_b = torch.rand(
        256, DIM + 1, device=DEVICE
    )

    rows = torch.arange(256, device=DEVICE)

    axes = torch.randint(
        0, DIM, (256,), device=DEVICE
    )

    X_b[rows, axes] = torch.randint(
        0, 2, (256,), device=DEVICE
    ).float()

    # 4. Physics loss
    residual = heat_residual(
        model, X_f, ALPHA
    )

    loss_physics = torch.mean(residual**2)

    # 5. Initial condition loss
    predicted_initial = model(X_i)

    loss_initial = torch.mean(
        (predicted_initial - T_initial)**2
    )

    # 6. Boundary condition loss
    predicted_boundary = model(X_b)

    loss_boundary = torch.mean(
        predicted_boundary**2
    )

    # 7. Total loss
    loss = (
        loss_physics
        + 10 * loss_initial
        + 10 * loss_boundary
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    history["total"].append(loss.item())
    history["physics"].append(loss_physics.item())
    history["initial"].append(loss_initial.item())
    history["boundary"].append(loss_boundary.item())

    if (epoch + 1) % 100 == 0:

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Total: {loss.item():.6f} | "
            f"PDE: {loss_physics.item():.6f} | "
            f"IC: {loss_initial.item():.6f} | "
            f"BC: {loss_boundary.item():.6f}"
        )


# Save the trained model
Path("checkpoints").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

torch.save(
    {
        "model_state": model.state_dict(),
        "dim": DIM,
        "alpha": ALPHA
    },
    f"checkpoints/heat_pinn_{DIM}d.pth"
)


# Independent validation points
model.eval()

X_test = torch.rand(
    5000, DIM + 1, device=DEVICE
)

with torch.no_grad():

    predicted = model(X_test)

    actual = analytical_solution(
        X_test, ALPHA
    )

    mae = torch.mean(
        torch.abs(predicted - actual)
    )

    rmse = torch.sqrt(
        torch.mean((predicted - actual)**2)
    )

    relative_l2 = (
        torch.linalg.vector_norm(predicted - actual)
        / torch.linalg.vector_norm(actual)
    )


# PDE derivatives require autograd
pde_rmse = torch.sqrt(
    torch.mean(
        heat_residual(
            model, X_test[:1000], ALPHA
        )**2
    )
)

print("\nValidation Results")
print("MAE:", mae.item())
print("RMSE:", rmse.item())
print("Relative L2 Error:", relative_l2.item())
print("PDE Residual RMSE:", pde_rmse.item())

# Plot training losses
for name, values in history.items():

    plt.semilogy(values, label=name)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(f"{DIM}D Heat PINN Training")
plt.legend()
plt.grid(True)

plt.savefig(
    f"results/loss_{DIM}d.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("Training completed.")