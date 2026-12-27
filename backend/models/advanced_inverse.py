"""Advanced inverse physics discovery with identifiability and uncertainty estimation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from models.advanced_pinn import AdvancedThermalPINN
from physics.materials_library import DimensionlessScale, MaterialProperty


@dataclass
class ParameterBound:
    """Physical bounds and initial guess for an identifiable parameter."""

    name: str
    init_value: float
    min_value: float
    max_value: float


class BoundedPhysicalParameters(nn.Module):
    """Positive, bounded parameterisation via scaled sigmoid."""

    def __init__(self, specs: List[ParameterBound]):
        super().__init__()
        self.specs = specs
        self.raw_params = nn.ParameterDict()
        for spec in specs:
            if not (spec.min_value < spec.init_value < spec.max_value):
                raise ValueError(
                    f"init_value for {spec.name} must lie strictly inside ({spec.min_value}, {spec.max_value})"
                )
            frac = (spec.init_value - spec.min_value) / (spec.max_value - spec.min_value)
            logit = math.log(frac / (1.0 - frac))
            self.raw_params[spec.name] = nn.Parameter(torch.tensor(logit, dtype=torch.float32))

    def values(self) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for spec in self.specs:
            sig = torch.sigmoid(self.raw_params[spec.name])
            out[spec.name] = spec.min_value + (spec.max_value - spec.min_value) * sig
        return out


def load_sensor_observations(
    path: str | Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load sensor (x, y, z, t, T_K) from CSV or JSON, handling missing values."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else data["observations"]
        coords = np.array([[r["x"], r["y"], r["z"], r["t"]] for r in rows], dtype=np.float64)
        temps = np.array([r.get("T_K", np.nan) for r in rows], dtype=np.float64)
    elif p.suffix.lower() == ".csv":
        coords_list, temps_list = [], []
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                coords_list.append(
                    [float(row["x"]), float(row["y"]), float(row["z"]), float(row["t"])]
                )
                val = row.get("T_K", row.get("T", ""))
                temps_list.append(float(val) if val not in {"", "nan", "NaN", "null"} else np.nan)
        coords = np.array(coords_list, dtype=np.float64)
        temps = np.array(temps_list, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported sensor file format: {p.suffix}")

    valid_mask = ~np.isnan(temps)
    return coords[valid_mask], temps[valid_mask], valid_mask


def generate_synthetic_sensors(
    coords_norm: np.ndarray,
    true_fn: callable,
    noise_std_k: float = 1.5,
    missing_fraction: float = 0.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic noisy sensor observations with optional missing measurements."""
    rng = np.random.default_rng(seed)
    clean_T = np.asarray(true_fn(coords_norm), dtype=np.float64).reshape(-1)
    noisy_T = clean_T + rng.normal(0.0, noise_std_k, size=clean_T.shape)
    keep_mask = rng.random(len(noisy_T)) >= missing_fraction
    return coords_norm[keep_mask], noisy_T[keep_mask], clean_T[keep_mask]


def compute_parameter_sensitivity(
    forward_fn: callable,
    params_dict: Dict[str, float],
    rel_step: float = 1e-3,
) -> Dict:
    """Assess parameter identifiability via finite-difference Jacobian & condition number."""
    names = list(params_dict.keys())
    base_pred = np.asarray(forward_fn(params_dict), dtype=np.float64).reshape(-1)
    jac = np.zeros((len(base_pred), len(names)), dtype=np.float64)

    for j, name in enumerate(names):
        p_plus = dict(params_dict)
        delta = max(abs(params_dict[name]) * rel_step, 1e-6)
        p_plus[name] = params_dict[name] + delta
        pred_plus = np.asarray(forward_fn(p_plus), dtype=np.float64).reshape(-1)
        jac[:, j] = (pred_plus - base_pred) / delta

    # Normalise columns by parameter magnitude for dimensionless sensitivity comparison
    col_norms = np.linalg.norm(jac, axis=0)
    _, singular_vals, _ = np.linalg.svd(jac, full_matrices=False)
    cond = float(singular_vals[0] / max(singular_vals[-1], 1e-12)) if len(singular_vals) > 0 else float("inf")

    return {
        "parameters": names,
        "column_sensitivities": {n: float(s) for n, s in zip(names, col_norms)},
        "singular_values": singular_vals.tolist(),
        "condition_number": cond,
        "identifiable_warning": cond > 1e4 or any(s < 1e-8 for s in col_norms),
    }


def discover_parameters(
    x_pde: torch.Tensor,
    x_sensor: torch.Tensor,
    theta_sensor: torch.Tensor,
    material: MaterialProperty,
    scale: DimensionlessScale,
    param_specs: List[ParameterBound],
    epochs: int = 250,
    lr: float = 2e-3,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict:
    """Jointly train a PINN and bounded physical parameters (k, Q, etc.)."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    model = AdvancedThermalPINN(width=48, depth=3, arch="resnet", seed=seed).to(dev)
    phys_params = BoundedPhysicalParameters(param_specs).to(dev)

    x_pde = x_pde.to(dev)
    x_sensor = x_sensor.to(dev)
    theta_sensor = theta_sensor.to(dev)

    opt = torch.optim.Adam(
        [
            {"params": model.parameters(), "lr": lr},
            {"params": phys_params.parameters(), "lr": lr * 3.0},
        ]
    )

    history: List[Dict[str, float]] = []
    inv_L = 1.0 / scale.length_scale_m

    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        X = x_pde.detach().clone().requires_grad_(True)
        theta = model(X)
        grads = torch.autograd.grad(theta, X, grad_outputs=torch.ones_like(theta), create_graph=True)[0]
        dT_dt = (scale.t_scale_k / scale.time_scale_s) * grads[:, 3:4]

        laplacian = torch.zeros_like(theta)
        for axis in range(3):
            g_i = grads[:, axis : axis + 1]
            g_ii = torch.autograd.grad(g_i, X, grad_outputs=torch.ones_like(g_i), create_graph=True)[0][
                :, axis : axis + 1
            ]
            laplacian = laplacian + g_ii
        laplacian_T = scale.t_scale_k * (inv_L**2) * laplacian

        vals = phys_params.values()
        k_est = vals.get("conductivity", torch.tensor(material.conductivity_ref, device=dev))
        q_est = vals.get("heat_source", torch.tensor(0.0, device=dev))

        norm_factor = material.density * material.specific_heat_ref * scale.t_scale_k / scale.time_scale_s
        res_pde = (k_est * laplacian_T + q_est - material.density * material.specific_heat_ref * dT_dt) / norm_factor
        loss_pde = torch.mean(res_pde**2)

        pred_s = model(x_sensor)
        loss_data = torch.mean((pred_s - theta_sensor) ** 2)
        loss = loss_pde + 10.0 * loss_data
        loss.backward()
        opt.step()

        if epoch % 25 == 0 or epoch == epochs:
            entry = {"epoch": epoch, "loss": float(loss.item())}
            for name, v in vals.items():
                entry[name] = float(v.detach().item())
            history.append(entry)

    final_vals = {name: float(v.detach().item()) for name, v in phys_params.values().items()}
    return {"estimated": final_vals, "history": history, "model": model}


def estimate_uncertainty_ensemble(
    x_pde: torch.Tensor,
    x_sensor: torch.Tensor,
    theta_sensor: torch.Tensor,
    material: MaterialProperty,
    scale: DimensionlessScale,
    param_specs: List[ParameterBound],
    n_runs: int = 3,
    epochs: int = 200,
    base_seed: int = 42,
) -> Dict:
    """Run repeated seeded inverse discovery to compute mean, std, and 95% CI."""
    runs: List[Dict[str, float]] = []
    for i in range(n_runs):
        res = discover_parameters(
            x_pde=x_pde,
            x_sensor=x_sensor,
            theta_sensor=theta_sensor,
            material=material,
            scale=scale,
            param_specs=param_specs,
            epochs=epochs,
            seed=base_seed + i * 17,
        )
        runs.append(res["estimated"])

    summary: Dict[str, Dict[str, float]] = {}
    for spec in param_specs:
        arr = np.array([r[spec.name] for r in runs], dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if n_runs > 1 else 0.0
        half_ci = 1.96 * std / math.sqrt(max(n_runs, 1))
        summary[spec.name] = {
            "mean": mean,
            "std": std,
            "ci95_low": mean - half_ci,
            "ci95_high": mean + half_ci,
        }
    return {"n_runs": n_runs, "parameters": summary, "runs": runs}
