"""Procedural synthetic turbine blade generator for benchmark validation.

Produces a watertight 3D twisted, tapered cambered airfoil mesh in physical
meters, optionally containing internal cylindrical cooling channels.
All outputs are explicitly tagged as synthetic benchmark geometry.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np
import trimesh


@dataclass(frozen=True)
class BladeParameters:
    """Physical parameters for the synthetic benchmark turbine blade (meters)."""

    span: float = 0.12
    root_chord: float = 0.05
    tip_chord: float = 0.032
    max_thickness_ratio: float = 0.14
    camber_ratio: float = 0.06
    twist_deg: float = 35.0
    n_span: int = 32
    n_profile: int = 48
    include_cooling_channels: bool = True
    n_cooling_channels: int = 2
    cooling_channel_radius: float = 0.0014
    cooling_channel_margin: float = 0.012


def _naca_cambered_section(
    n_profile: int,
    chord: float,
    thickness_ratio: float,
    camber_ratio: float,
) -> np.ndarray:
    """Return closed 2D airfoil loop (n_profile, 2) ordered CCW in local (x, y).

    Leading edge is near x = -0.5 * chord, trailing edge at x = +0.5 * chord.
    """
    n_half = n_profile // 2
    beta = np.linspace(0.0, np.pi, n_half + 1)
    xc = 0.5 * (1.0 - np.cos(beta))  # cosine clustering at LE and TE

    # NACA 4-digit thickness distribution (closed trailing edge: -0.1036)
    yt = 5.0 * thickness_ratio * (
        0.2969 * np.sqrt(np.clip(xc, 0.0, 1.0))
        - 0.1260 * xc
        - 0.3516 * xc**2
        + 0.2843 * xc**3
        - 0.1036 * xc**4
    )

    # Parabolic camber line peaking at x/c = 0.4
    p = 0.4
    yc = np.where(
        xc < p,
        camber_ratio / (p**2) * (2.0 * p * xc - xc**2),
        camber_ratio / ((1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc**2),
    )

    x_upper = (xc - 0.5) * chord
    y_upper = (yc + yt) * chord

    x_lower = (xc - 0.5) * chord
    y_lower = (yc - yt) * chord

    # Build CCW loop: TE -> upper -> LE -> lower -> (back to TE)
    xu = x_upper[::-1][:-1]
    yu = y_upper[::-1][:-1]
    xl = x_lower[:-1]
    yl = y_lower[:-1]

    xs = np.concatenate([xu, xl])
    ys = np.concatenate([yu, yl])
    return np.column_stack([xs, ys])


def _loft_closed_tube(rings: List[np.ndarray], invert_normals: bool = False) -> trimesh.Trimesh:
    """Loft a sequence of 3D closed rings into a watertight triangulated surface."""
    n_rings = len(rings)
    n_pts = rings[0].shape[0]
    vertices = np.vstack(rings)

    faces: List[List[int]] = []
    for r in range(n_rings - 1):
        base0 = r * n_pts
        base1 = (r + 1) * n_pts
        for i in range(n_pts):
            j = (i + 1) % n_pts
            v00 = base0 + i
            v01 = base0 + j
            v10 = base1 + i
            v11 = base1 + j
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])

    # Cap bottom ring (z_min) using centroid fan
    bot_center_idx = len(vertices)
    bot_center = rings[0].mean(axis=0, keepdims=True)
    vertices = np.vstack([vertices, bot_center])
    for i in range(n_pts):
        j = (i + 1) % n_pts
        faces.append([bot_center_idx, j, i])

    # Cap top ring (z_max) using centroid fan
    top_center_idx = len(vertices)
    top_center = rings[-1].mean(axis=0, keepdims=True)
    vertices = np.vstack([vertices, top_center])
    top_base = (n_rings - 1) * n_pts
    for i in range(n_pts):
        j = (i + 1) % n_pts
        faces.append([top_center_idx, top_base + i, top_base + j])

    faces_arr = np.asarray(faces, dtype=np.int64)
    if invert_normals:
        faces_arr = faces_arr[:, ::-1]

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces_arr, process=True)
    mesh.fix_normals()
    if invert_normals:
        # Ensure normals point inward for internal cooling cavities
        if mesh.volume > 0:
            mesh.invert()
    return mesh


def _build_cooling_channel(
    params: BladeParameters,
    xc_frac: float,
    n_radial: int = 16,
) -> trimesh.Trimesh:
    """Create a closed internal cooling channel along the blade span (inward normals)."""
    z_start = params.cooling_channel_margin
    z_end = params.span - params.cooling_channel_margin
    zs = np.linspace(z_start, z_end, max(8, params.n_span // 2))
    angles_circle = np.linspace(0.0, 2.0 * np.pi, n_radial, endpoint=False)

    rings: List[np.ndarray] = []
    for z in zs:
        frac = z / params.span
        chord = params.root_chord * (1.0 - frac) + params.tip_chord * frac
        twist = np.deg2rad(params.twist_deg) * frac

        # Camber-line center at xc_frac
        p = 0.4
        if xc_frac < p:
            yc = params.camber_ratio / (p**2) * (2.0 * p * xc_frac - xc_frac**2)
        else:
            yc = params.camber_ratio / ((1.0 - p) ** 2) * (
                (1.0 - 2.0 * p) + 2.0 * p * xc_frac - xc_frac**2
            )
        cx_local = (xc_frac - 0.5) * chord
        cy_local = yc * chord

        # Shrink radius near tip so channel stays strictly inside blade thickness
        r_local = params.cooling_channel_radius * (1.0 - 0.25 * frac)
        px = cx_local + r_local * np.cos(angles_circle)
        py = cy_local + r_local * np.sin(angles_circle)

        cos_t, sin_t = np.cos(twist), np.sin(twist)
        rx = px * cos_t - py * sin_t
        ry = px * sin_t + py * cos_t
        rz = np.full_like(rx, z)
        rings.append(np.column_stack([rx, ry, rz]))

    return _loft_closed_tube(rings, invert_normals=True)


def generate_synthetic_blade(
    params: BladeParameters | None = None,
) -> Tuple[trimesh.Trimesh, np.ndarray, Dict]:
    """Generate a watertight synthetic turbine blade mesh and cooling-channel mask.

    Returns
    -------
    mesh : trimesh.Trimesh
        Watertight surface mesh in physical meters (Z = span, X = chord, Y = thickness).
    is_cooling_face : np.ndarray (bool, shape=(n_faces,))
        True for faces belonging to internal cooling channels.
    metadata : dict
        Explicit synthetic geometry provenance and parameters.
    """
    if params is None:
        params = BladeParameters()

    zs = np.linspace(0.0, params.span, params.n_span)
    outer_rings: List[np.ndarray] = []

    for z in zs:
        frac = z / params.span
        chord = params.root_chord * (1.0 - frac) + params.tip_chord * frac
        twist = np.deg2rad(params.twist_deg) * frac

        sec = _naca_cambered_section(
            n_profile=params.n_profile,
            chord=chord,
            thickness_ratio=params.max_thickness_ratio,
            camber_ratio=params.camber_ratio,
        )
        cos_t, sin_t = np.cos(twist), np.sin(twist)
        rx = sec[:, 0] * cos_t - sec[:, 1] * sin_t
        ry = sec[:, 0] * sin_t + sec[:, 1] * cos_t
        rz = np.full(sec.shape[0], z)
        outer_rings.append(np.column_stack([rx, ry, rz]))

    outer_mesh = _loft_closed_tube(outer_rings, invert_normals=False)
    is_cooling_parts = [np.zeros(len(outer_mesh.faces), dtype=bool)]
    meshes = [outer_mesh]

    if params.include_cooling_channels and params.n_cooling_channels > 0:
        # Place channels in the thickest region (xc in [0.28, 0.52])
        xc_positions = np.linspace(0.28, 0.52, params.n_cooling_channels)
        for xc_pos in xc_positions:
            ch = _build_cooling_channel(params, float(xc_pos))
            meshes.append(ch)
            is_cooling_parts.append(np.ones(len(ch.faces), dtype=bool))

    combined = trimesh.util.concatenate(meshes)
    is_cooling_face = np.concatenate(is_cooling_parts)

    metadata = {
        "is_synthetic": True,
        "provenance": "procedural_benchmark_naca_twisted_blade",
        "units": "meters",
        "parameters": asdict(params),
    }
    return combined, is_cooling_face, metadata
