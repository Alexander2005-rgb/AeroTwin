"""General 3D transient heat conduction PDE and boundary condition operators.

Governing equation:
    div(k(x, T) * grad(T)) + Q(x, t, T) = rho * cp(T) * dT/dt

Note: This module models thermal conduction and boundary heat transfer only.
It does not compute thermoelastic stress or mechanical deformation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import torch

from physics.materials_library import (
    STEFAN_BOLTZMANN,
    DimensionlessScale,
    MaterialProperty,
)


@dataclass(frozen=True)
class BoundaryConditionSpec:
    """Thermal boundary condition specification for a blade surface region."""

    region: str
    bc_type: str  # "dirichlet", "neumann", "robin", "radiation"
    value: float  # T_D [K], q'' [W/m^2], or T_inf [K]
    h_conv: float = 0.0  # W / (m^2 * K) for Robin BC
    emissivity: float = 0.0  # [0, 1] for radiation BC


def default_turbine_blade_bcs(
    gas_temp_k: float = 1150.0,
    coolant_temp_k: float = 520.0,
    root_temp_k: float = 650.0,
    h_gas: float = 1200.0,
    h_coolant: float = 2500.0,
) -> Dict[str, BoundaryConditionSpec]:
    """Return realistic configurable thermal BCs for turbine blade heating/cooling."""
    return {
        "leading_edge": BoundaryConditionSpec(
            region="leading_edge", bc_type="robin", value=gas_temp_k, h_conv=h_gas * 1.4
        ),
        "pressure_surface": BoundaryConditionSpec(
            region="pressure_surface", bc_type="robin", value=gas_temp_k, h_conv=h_gas
        ),
        "suction_surface": BoundaryConditionSpec(
            region="suction_surface", bc_type="robin", value=gas_temp_k, h_conv=h_gas * 0.9
        ),
        "trailing_edge": BoundaryConditionSpec(
            region="trailing_edge", bc_type="robin", value=gas_temp_k, h_conv=h_gas * 1.1
        ),
        "blade_tip": BoundaryConditionSpec(
            region="blade_tip", bc_type="robin", value=gas_temp_k, h_conv=h_gas * 0.8
        ),
        "blade_root": BoundaryConditionSpec(
            region="blade_root", bc_type="dirichlet", value=root_temp_k
        ),
        "cooling_channel": BoundaryConditionSpec(
            region="cooling_channel", bc_type="robin", value=coolant_temp_k, h_conv=h_coolant
        ),
    }


def transient_heat_residual(
    model: torch.nn.Module,
    coords_norm: torch.Tensor,
    material: MaterialProperty,
    scale: DimensionlessScale,
    k_spatial_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    heat_source_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    temperature_dependent: bool = True,
) -> torch.Tensor:
    """Compute dimensionless residual of div(k(x,T) grad(T)) + Q = rho*cp(T)*dT/dt.

    coords_norm: shape (N, 4) where columns are (x*, y*, z*, t*) in [-1, 1]^3 x [0, 1].
    Model outputs dimensionless temperature theta = (T - T_ref) / T_scale.
    """
    X = coords_norm.detach().clone().requires_grad_(True)
    theta = model(X)
    T_phys = scale.to_physical_temp(theta)

    if theta.requires_grad:
        grads = torch.autograd.grad(
            theta, X, grad_outputs=torch.ones_like(theta), create_graph=True, allow_unused=True
        )[0]
    else:
        grads = None
    if grads is None:
        grads = torch.zeros_like(X)

    # dT/dt = (T_scale / time_scale) * d(theta)/d(t*)
    dtheta_dt = grads[:, 3:4]
    dT_dt = (scale.t_scale_k / scale.time_scale_s) * dtheta_dt

    # k(x, T)
    if temperature_dependent:
        k_val = material.conductivity(T_phys)
        cp_val = material.specific_heat(T_phys)
    else:
        k_val = torch.full_like(T_phys, material.conductivity_ref)
        cp_val = torch.full_like(T_phys, material.specific_heat_ref)

    if k_spatial_fn is not None:
        k_val = k_val * k_spatial_fn(X[:, :3])

    # div(k * grad(T)) where grad_phys = (1 / L) * grad_norm
    inv_L = 1.0 / scale.length_scale_m
    div_flux = torch.zeros_like(T_phys)
    for axis in range(3):
        dT_dxi = scale.t_scale_k * inv_L * grads[:, axis : axis + 1]
        flux_i = k_val * dT_dxi
        dflux_i_full = torch.autograd.grad(
            flux_i, X, grad_outputs=torch.ones_like(flux_i), create_graph=True, allow_unused=True
        )[0]
        dflux_i = dflux_i_full[:, axis : axis + 1] if dflux_i_full is not None else torch.zeros_like(T_phys)
        div_flux = div_flux + inv_L * dflux_i

    Q = heat_source_fn(X) if heat_source_fn is not None else 0.0
    rhs = material.density * cp_val * dT_dt

    # Scale residual to O(1) by dividing by (rho * cp_ref * T_scale / time_scale)
    norm_factor = material.density * material.specific_heat_ref * scale.t_scale_k / scale.time_scale_s
    return (div_flux + Q - rhs) / norm_factor


def boundary_operator_residual(
    model: torch.nn.Module,
    coords_norm: torch.Tensor,
    normals: torch.Tensor,
    bc: BoundaryConditionSpec,
    material: MaterialProperty,
    scale: DimensionlessScale,
) -> torch.Tensor:
    """Compute dimensionless boundary residual for Dirichlet, Neumann, Robin, or Radiation."""
    X = coords_norm.detach().clone().requires_grad_(True)
    theta = model(X)
    T_phys = scale.to_physical_temp(theta)

    if bc.bc_type == "dirichlet":
        theta_target = scale.to_dimensionless_temp(bc.value)
        return theta - theta_target

    if theta.requires_grad:
        grads = torch.autograd.grad(
            theta, X, grad_outputs=torch.ones_like(theta), create_graph=True, allow_unused=True
        )[0]
    else:
        grads = None
    if grads is None:
        grads = torch.zeros_like(X)
    inv_L = 1.0 / scale.length_scale_m
    grad_T_phys = scale.t_scale_k * inv_L * grads[:, :3]
    dT_dn = torch.sum(grad_T_phys * normals, dim=1, keepdim=True)
    k_val = material.conductivity(T_phys)
    heat_flux_out = -k_val * dT_dn  # -k dT/dn

    flux_scale = max(material.conductivity_ref * scale.t_scale_k * inv_L, 1.0)

    if bc.bc_type == "neumann":
        return (heat_flux_out - bc.value) / flux_scale
    if bc.bc_type == "robin":
        return (heat_flux_out - bc.h_conv * (T_phys - bc.value)) / flux_scale
    if bc.bc_type == "radiation":
        rad_flux = bc.emissivity * STEFAN_BOLTZMANN * (T_phys**4 - bc.value**4)
        return (heat_flux_out - rad_flux) / flux_scale

    raise ValueError(f"Unsupported bc_type '{bc.bc_type}'")


def interface_continuity_residuals(
    model_a: torch.nn.Module,
    model_b: torch.nn.Module,
    coords_norm: torch.Tensor,
    normals: torch.Tensor,
    mat_a: MaterialProperty,
    mat_b: MaterialProperty,
    scale: DimensionlessScale,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Enforce temperature and heat-flux continuity across a multi-material interface."""
    X = coords_norm.detach().clone().requires_grad_(True)
    theta_a = model_a(X)
    theta_b = model_b(X)

    temp_jump = theta_a - theta_b

    if theta_a.requires_grad:
        grad_a_full = torch.autograd.grad(
            theta_a, X, grad_outputs=torch.ones_like(theta_a), create_graph=True, allow_unused=True
        )[0]
        grad_a = grad_a_full[:, :3] if grad_a_full is not None else torch.zeros_like(X[:, :3])
    else:
        grad_a = torch.zeros_like(X[:, :3])
    if theta_b.requires_grad:
        grad_b_full = torch.autograd.grad(
            theta_b, X, grad_outputs=torch.ones_like(theta_b), create_graph=True, allow_unused=True
        )[0]
        grad_b = grad_b_full[:, :3] if grad_b_full is not None else torch.zeros_like(X[:, :3])
    else:
        grad_b = torch.zeros_like(X[:, :3])

    flux_a = mat_a.conductivity(scale.to_physical_temp(theta_a)) * torch.sum(
        grad_a * normals, dim=1, keepdim=True
    )
    flux_b = mat_b.conductivity(scale.to_physical_temp(theta_b)) * torch.sum(
        grad_b * normals, dim=1, keepdim=True
    )
    flux_scale = max(mat_a.conductivity_ref, mat_b.conductivity_ref)
    flux_jump = (flux_a - flux_b) / flux_scale
    return temp_jump, flux_jump
