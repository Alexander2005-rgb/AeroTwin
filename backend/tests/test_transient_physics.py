"""Tests for Phase 2 material library and general 3D transient heat physics."""

from __future__ import annotations

import math
import torch
import torch.nn as nn

from physics.materials_library import (
    DimensionlessScale,
    MaterialProperty,
    get_material,
    list_materials,
    register_material,
)
from physics.transient_heat import (
    BoundaryConditionSpec,
    boundary_operator_residual,
    default_turbine_blade_bcs,
    interface_continuity_residuals,
    transient_heat_residual,
)


def test_materials_library_and_custom_registration():
    mats = list_materials()
    for key in ["inconel_718", "cmsx_4", "ti_6al_4v", "ss_316l", "al_6061"]:
        assert key in mats
        assert mats[key]["provenance"]

    inc = get_material("inconel_718")
    assert inc.is_illustrative is False
    assert inc.conductivity(800.0) > inc.conductivity(300.0)

    custom = MaterialProperty(
        id="test_ceramic",
        name="Test TBC Ceramic",
        category="TBC",
        density=5800.0,
        specific_heat_ref=600.0,
        conductivity_ref=2.1,
        valid_temp_range_k=(300.0, 1500.0),
        provenance="Unit test synthetic material",
        is_illustrative=True,
    )
    register_material(custom)
    assert get_material("test_ceramic").conductivity_ref == 2.1


class _AnalyticalPlaneWaveModel(nn.Module):
    """Exact solution T(x,y,z,t) = exp(-alpha * pi^2 * t_phys) * sin(pi * x_phys / L)."""

    def __init__(self, alpha: float, scale: DimensionlessScale):
        super().__init__()
        self.alpha = alpha
        self.scale = scale

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x_phys = coords[:, 0:1] * self.scale.length_scale_m
        t_phys = coords[:, 3:4] * self.scale.time_scale_s
        L = self.scale.length_scale_m
        return torch.exp(-self.alpha * (math.pi / L) ** 2 * t_phys) * torch.sin(math.pi * x_phys / L)


def test_transient_heat_residual_exact_for_analytical_solution():
    mat = MaterialProperty(
        id="const_test",
        name="Constant Prop Test",
        category="Test",
        density=8000.0,
        specific_heat_ref=500.0,
        conductivity_ref=20.0,
        valid_temp_range_k=(200.0, 2000.0),
        provenance="Analytical verification",
        is_illustrative=True,
    )
    scale = DimensionlessScale(length_scale_m=0.05, time_scale_s=10.0, t_ref_k=300.0, t_scale_k=100.0)
    model = _AnalyticalPlaneWaveModel(alpha=mat.diffusivity_ref(), scale=scale)
    coords = torch.rand(64, 4, dtype=torch.float32) * 0.8 + 0.1

    res = transient_heat_residual(
        model, coords, mat, scale, temperature_dependent=False
    )
    assert torch.max(torch.abs(res)).item() < 1e-5


def test_boundary_operators_and_interface_continuity():
    mat = get_material("inconel_718")
    scale = DimensionlessScale()
    bcs = default_turbine_blade_bcs()
    assert "cooling_channel" in bcs

    class _ConstModel(nn.Module):
        def __init__(self, theta_val: float):
            super().__init__()
            self.theta_val = theta_val

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device) + self.theta_val

    # Constant T = 650 K -> Dirichlet BC=650 K residual == 0; Robin BC T_inf=650 K residual == 0
    theta_650 = scale.to_dimensionless_temp(650.0)
    m = _ConstModel(theta_650)
    coords = torch.rand(16, 4)
    normals = torch.tensor([[1.0, 0.0, 0.0]] * 16)

    r_dir = boundary_operator_residual(
        m, coords, normals, BoundaryConditionSpec("root", "dirichlet", 650.0), mat, scale
    )
    r_rob = boundary_operator_residual(
        m, coords, normals, BoundaryConditionSpec("tip", "robin", 650.0, h_conv=500.0), mat, scale
    )
    r_rad = boundary_operator_residual(
        m, coords, normals, BoundaryConditionSpec("le", "radiation", 650.0, emissivity=0.8), mat, scale
    )
    assert torch.max(torch.abs(r_dir)).item() < 1e-6
    assert torch.max(torch.abs(r_rob)).item() < 1e-6
    assert torch.max(torch.abs(r_rad)).item() < 1e-6

    t_jump, f_jump = interface_continuity_residuals(
        m, m, coords, normals, mat, get_material("ti_6al_4v"), scale
    )
    assert torch.max(torch.abs(t_jump)).item() < 1e-6
    assert torch.max(torch.abs(f_jump)).item() < 1e-6
