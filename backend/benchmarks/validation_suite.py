"""Three-level scientific validation & geometry-aware FVM thermal conduction solver."""

from __future__ import annotations

import time
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch

from physics.materials_library import DimensionlessScale, MaterialProperty
from physics.transient_heat import transient_heat_residual


def compute_error_metrics(pred: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    """Compute Level 1/3 error metrics between predicted and reference temperatures."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    diff = p - r
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    max_err = float(np.max(np.abs(diff)))
    ref_norm = float(np.linalg.norm(r))
    rel_l2 = float(np.linalg.norm(diff) / max(ref_norm, 1e-12))
    return {
        "mae": mae,
        "rmse": rmse,
        "relative_l2": rel_l2,
        "max_abs_error": max_err,
    }


def analytical_verification(
    model: torch.nn.Module,
    coords_norm: torch.Tensor,
    analytical_fn: Callable[[torch.Tensor], torch.Tensor],
    material: MaterialProperty,
    scale: DimensionlessScale,
) -> Dict[str, float]:
    """Level 1: Validate PINN against analytical solution and PDE residual."""
    model.eval()
    with torch.no_grad():
        pred_theta = model(coords_norm)
        ref_theta = analytical_fn(coords_norm)
    pred_T = scale.to_physical_temp(pred_theta).cpu().numpy()
    ref_T = scale.to_physical_temp(ref_theta).cpu().numpy()
    metrics = compute_error_metrics(pred_T, ref_T)

    res = transient_heat_residual(
        model, coords_norm, material, scale, temperature_dependent=False
    ).detach().cpu().numpy()
    metrics["pde_residual_rmse"] = float(np.sqrt(np.mean(res**2)))
    return metrics


def solve_tet_fvm_heat(
    vertices: np.ndarray,
    tets: np.ndarray,
    material: MaterialProperty,
    t_init_k: float = 600.0,
    t_amb_k: float = 1000.0,
    h_conv: float = 1200.0,
    duration_s: float = 1.0,
    dt: Optional[float] = None,
) -> Dict:
    """Level 2: Geometry-aware 3D Finite-Volume thermal conduction solver on tetrahedra.

    Note: Models pure thermal conduction + convective Robin boundary condition.
    This is NOT a CFD / conjugate heat transfer solver.
    """
    t0 = time.perf_counter()
    v0 = vertices[tets[:, 0]]
    v1 = vertices[tets[:, 1]]
    v2 = vertices[tets[:, 2]]
    v3 = vertices[tets[:, 3]]
    centroids = 0.25 * (v0 + v1 + v2 + v3)
    volumes = np.abs(np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0)) / 6.0
    volumes = np.maximum(volumes, 1e-15)

    # Build face-to-tet adjacency
    face_map: Dict[Tuple[int, int, int], list[Tuple[int, np.ndarray]]] = {}
    local_faces = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    for tet_idx, tet in enumerate(tets):
        for a, b, c in local_faces:
            key = tuple(sorted((int(tet[a]), int(tet[b]), int(tet[c]))))
            p0, p1, p2 = vertices[key[0]], vertices[key[1]], vertices[key[2]]
            area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
            face_map.setdefault(key, []).append((tet_idx, area))

    int_i, int_j, int_trans = [], [], []
    bnd_tet, bnd_area = [], []

    k = material.conductivity_ref
    alpha = material.diffusivity_ref()

    for _, owners in face_map.items():
        if len(owners) == 2:
            ti, area = owners[0]
            tj, _ = owners[1]
            dist = max(float(np.linalg.norm(centroids[tj] - centroids[ti])), 1e-9)
            trans = k * area / dist
            int_i.append(ti)
            int_j.append(tj)
            int_trans.append(trans)
        elif len(owners) == 1:
            ti, area = owners[0]
            bnd_tet.append(ti)
            bnd_area.append(area)

    int_i_arr = np.asarray(int_i, dtype=np.int64)
    int_j_arr = np.asarray(int_j, dtype=np.int64)
    int_trans_arr = np.asarray(int_trans, dtype=np.float64)
    bnd_tet_arr = np.asarray(bnd_tet, dtype=np.int64)
    bnd_area_arr = np.asarray(bnd_area, dtype=np.float64)

    rho_cp = material.density * material.specific_heat_ref
    # Stable explicit time step based on min cell volume / conductance
    min_vol = float(np.min(volumes))
    max_trans = float(np.max(int_trans_arr)) if len(int_trans_arr) > 0 else 1e-6
    dt_crit = 0.25 * rho_cp * min_vol / max(max_trans + h_conv * np.max(bnd_area_arr, initial=1e-6), 1e-9)
    dt_used = min(dt, dt_crit) if dt is not None else dt_crit
    n_steps = max(1, int(np.ceil(duration_s / dt_used)))
    dt_used = duration_s / n_steps

    T = np.full(len(tets), t_init_k, dtype=np.float64)
    for _ in range(n_steps):
        rate = np.zeros_like(T)
        if len(int_i_arr) > 0:
            q_int = int_trans_arr * (T[int_j_arr] - T[int_i_arr])
            np.add.at(rate, int_i_arr, q_int)
            np.add.at(rate, int_j_arr, -q_int)
        if len(bnd_tet_arr) > 0:
            q_bnd = h_conv * bnd_area_arr * (t_amb_k - T[bnd_tet_arr])
            np.add.at(rate, bnd_tet_arr, q_bnd)
        T = T + (dt_used / (rho_cp * volumes)) * rate

    elapsed = time.perf_counter() - t0
    return {
        "solver": "3d_tet_fvm_thermal_conduction",
        "centroids": centroids,
        "volumes": volumes,
        "temperatures_k": T,
        "n_cells": int(len(tets)),
        "n_steps": int(n_steps),
        "dt_s": float(dt_used),
        "elapsed_s": float(elapsed),
        "t_min_k": float(np.min(T)),
        "t_max_k": float(np.max(T)),
        "t_mean_k": float(np.mean(T)),
        "alpha_m2_s": float(alpha),
    }


def compute_energy_conservation_error(
    T_start_k: np.ndarray,
    T_end_k: np.ndarray,
    cell_volumes: np.ndarray,
    net_boundary_heat_j: float,
    material: MaterialProperty,
) -> Dict[str, float]:
    """Verify conservation of thermal energy: dE = rho * cp * sum(V * (T_end - T_start))."""
    rho_cp = material.density * material.specific_heat_ref
    delta_E = float(rho_cp * np.sum(cell_volumes * (T_end_k - T_start_k)))
    abs_err = abs(delta_E - net_boundary_heat_j)
    rel_err = abs_err / max(abs(net_boundary_heat_j), abs(delta_E), 1e-9)
    return {
        "delta_energy_j": delta_E,
        "net_boundary_heat_j": float(net_boundary_heat_j),
        "abs_error_j": abs_err,
        "relative_error": rel_err,
    }
