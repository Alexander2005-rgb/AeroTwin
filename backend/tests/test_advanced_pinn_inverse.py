"""Tests for Phase 3 (Advanced PINN) and Phase 4 (Inverse Discovery & UQ)."""

from __future__ import annotations

import math
import torch

from models.advanced_inverse import (
    ParameterBound,
    compute_parameter_sensitivity,
    discover_parameters,
    estimate_uncertainty_ensemble,
    generate_synthetic_sensors,
)
from models.advanced_pinn import (
    AdvancedThermalPINN,
    PINNTrainer,
    TrainingConfig,
)
from physics.materials_library import DimensionlessScale, get_material


def test_advanced_pinn_architectures_and_hard_ic():
    coords = torch.rand(16, 4)
    coords_t0 = coords.clone()
    coords_t0[:, 3] = 0.0

    for arch in ["mlp", "resnet", "fourier_resnet"]:
        m = AdvancedThermalPINN(width=32, depth=3, arch=arch, hard_ic_theta=0.25, seed=42)
        out = m(coords)
        assert out.shape == (16, 1)
        out_t0 = m(coords_t0)
        assert torch.allclose(out_t0, torch.full_like(out_t0, 0.25), atol=1e-6)


def test_pinn_trainer_rar_and_checkpoint(tmp_path):
    mat = get_material("inconel_718")
    scale = DimensionlessScale()
    model = AdvancedThermalPINN(width=32, depth=3, arch="resnet", seed=42)
    cfg = TrainingConfig(epochs=10, rar_interval=5, rar_points=8, early_stop_patience=20)
    trainer = PINNTrainer(model, mat, scale, cfg, device=torch.device("cpu"))

    x_pde = torch.rand(32, 4)
    x_ic = (torch.rand(16, 4) * torch.tensor([1.0, 1.0, 1.0, 0.0]), torch.zeros(16, 1))
    hist = trainer.fit(x_pde, x_ic=x_ic, rar_sampler=lambda n: torch.rand(n, 4))
    assert len(hist) == 10

    ckpt_path = trainer.save_checkpoint(tmp_path / "adv_pinn.pth", extra={"phase": 3})
    loaded = trainer.load_checkpoint(ckpt_path)
    assert loaded["extra"]["phase"] == 3


def test_inverse_sensitivity_and_bounded_recovery():
    mat = get_material("inconel_718")
    scale = DimensionlessScale(length_scale_m=0.05, time_scale_s=10.0, t_ref_k=300.0, t_scale_k=100.0)

    # Sensitivity check on analytical heat conduction
    def analytical_eval(params: dict) -> list[float]:
        alpha = params["conductivity"] / (mat.density * mat.specific_heat_ref)
        t = 2.0
        xs = [0.01, 0.02, 0.03, 0.04]
        return [
            300.0 + 100.0 * math.exp(-alpha * (math.pi / 0.05) ** 2 * t) * math.sin(math.pi * x / 0.05)
            for x in xs
        ]

    sens = compute_parameter_sensitivity(analytical_eval, {"conductivity": 11.4})
    assert sens["column_sensitivities"]["conductivity"] > 0.0

    # Synthetic sensors from exact solution
    coords_np = torch.rand(48, 4).numpy()
    coords_np[:, 3] = coords_np[:, 3] * 0.5
    true_k = 15.0
    true_alpha = true_k / (mat.density * mat.specific_heat_ref)

    def true_temp_fn(c):
        x_p = c[:, 0] * scale.length_scale_m
        t_p = c[:, 3] * scale.time_scale_s
        return scale.t_ref_k + scale.t_scale_k * (
            torch.exp(torch.tensor(-true_alpha * (math.pi / scale.length_scale_m) ** 2 * t_p))
            * torch.sin(torch.tensor(math.pi * x_p / scale.length_scale_m))
        ).numpy()

    c_obs, t_obs, _ = generate_synthetic_sensors(coords_np, true_temp_fn, noise_std_k=0.5, seed=7)
    x_s = torch.tensor(c_obs, dtype=torch.float32)
    theta_s = torch.tensor(scale.to_dimensionless_temp(t_obs), dtype=torch.float32).unsqueeze(-1)
    x_pde = torch.rand(64, 4)

    uq = estimate_uncertainty_ensemble(
        x_pde=x_pde,
        x_sensor=x_s,
        theta_sensor=theta_s,
        material=mat,
        scale=scale,
        param_specs=[ParameterBound("conductivity", init_value=10.0, min_value=2.0, max_value=40.0)],
        n_runs=2,
        epochs=40,
    )
    k_stats = uq["parameters"]["conductivity"]
    assert 2.0 <= k_stats["mean"] <= 40.0
    assert k_stats["ci95_low"] <= k_stats["mean"] <= k_stats["ci95_high"]
