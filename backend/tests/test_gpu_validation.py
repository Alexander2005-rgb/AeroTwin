"""Tests for Phase 5 (GPU Scalability) and Phase 6 (3-Level Scientific Validation)."""

from __future__ import annotations

import torch

from benchmarks.validation_suite import (
    analytical_verification,
    compute_energy_conservation_error,
    compute_error_metrics,
    solve_tet_fvm_heat,
)
from geometry import BladeParameters, load_and_prepare_geometry
from models.advanced_pinn import AdvancedThermalPINN
from optimisation.device import get_device
from optimisation.gpu_scalability import (
    batched_infer_with_oom_recovery,
    benchmark_inference_workloads,
    try_compile_model,
)
from physics.materials_library import DimensionlessScale, get_material


def test_batched_inference_cpu_gpu_consistency():
    model = AdvancedThermalPINN(width=32, depth=3, arch="resnet", seed=42)
    pts = torch.rand(5000, 4).numpy()
    out_cpu, stats_cpu = batched_infer_with_oom_recovery(
        model, pts, device=torch.device("cpu"), initial_batch_size=1024
    )
    assert out_cpu.shape == (5000, 1)
    assert stats_cpu["throughput_pts_s"] > 0

    dev = get_device()
    if dev.type == "cuda":
        out_gpu, stats_gpu = batched_infer_with_oom_recovery(
            model, pts, device=dev, initial_batch_size=2048
        )
        assert stats_gpu["peak_vram_mb"] > 0
        assert torch.allclose(torch.from_numpy(out_cpu), torch.from_numpy(out_gpu), atol=1e-4)


def test_workload_benchmark_and_compile_fallback():
    dev = get_device()
    model = AdvancedThermalPINN(width=32, depth=3, arch="mlp", seed=42)
    compiled_or_eager, _, status = try_compile_model(model, device=dev)
    assert isinstance(status, str)

    res = benchmark_inference_workloads(
        compiled_or_eager, device=dev, workloads=(10_000, 100_000), batch_size=32768
    )
    assert len(res) == 2
    assert res[0]["n_points"] == 10_000
    assert res[1]["n_points"] == 100_000


def test_tet_fvm_solver_on_turbine_blade():
    domain = load_and_prepare_geometry(
        blade_params=BladeParameters(n_span=10, n_profile=20, include_cooling_channels=False),
        tet_interior_points=80,
    )
    mat = get_material("inconel_718")
    fvm = solve_tet_fvm_heat(
        vertices=domain.tet_vertices,
        tets=domain.tet_elements,
        material=mat,
        t_init_k=500.0,
        t_amb_k=1000.0,
        h_conv=1200.0,
        duration_s=0.5,
    )
    assert fvm["n_cells"] > 0
    # Heating from 500 K toward 1000 K ambient must raise mean temperature above 500 K and <= 1000 K
    assert 500.0 < fvm["t_mean_k"] <= 1000.0
    assert fvm["t_min_k"] >= 500.0 - 1e-6


def test_analytical_and_energy_metrics():
    scale = DimensionlessScale()
    mat = get_material("inconel_718")
    m = AdvancedThermalPINN(width=16, depth=2, arch="mlp", seed=1)
    coords = torch.rand(32, 4)
    metrics = analytical_verification(
        m, coords, lambda x: torch.zeros((x.shape[0], 1)), mat, scale
    )
    assert "mae" in metrics and "pde_residual_rmse" in metrics

    err = compute_error_metrics([300.0, 400.0], [300.0, 400.0])
    assert err["rmse"] == 0.0

    ec = compute_energy_conservation_error(
        T_start_k=torch.full((10,), 300.0).numpy(),
        T_end_k=torch.full((10,), 300.0).numpy(),
        cell_volumes=torch.full((10,), 1e-5).numpy(),
        net_boundary_heat_j=0.0,
        material=mat,
    )
    assert ec["abs_error_j"] == 0.0
