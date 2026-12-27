"""Tests for Phase 1 turbine blade geometry ingestion, validation, and sampling."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from geometry import (
    BladeParameters,
    BoundaryRegion,
    load_and_prepare_geometry,
)


def test_synthetic_blade_watertight_and_tagged():
    domain = load_and_prepare_geometry(
        blade_params=BladeParameters(n_span=16, n_profile=32, include_cooling_channels=True),
        tet_interior_points=120,
    )
    summary = domain.summary()
    assert domain.is_watertight is True
    assert summary["metadata"]["is_synthetic"] is True
    assert summary["volume_m3"] > 0.0
    assert summary["n_tetrahedra"] > 0

    regions = set(summary["boundary_regions"].keys())
    assert BoundaryRegion.BLADE_ROOT.value in regions
    assert BoundaryRegion.BLADE_TIP.value in regions
    assert BoundaryRegion.LEADING_EDGE.value in regions
    assert BoundaryRegion.TRAILING_EDGE.value in regions
    assert BoundaryRegion.COOLING_CHANNEL.value in regions


def test_interior_sampling_and_sdf_consistency():
    domain = load_and_prepare_geometry(
        blade_params=BladeParameters(n_span=16, n_profile=32, include_cooling_channels=True),
        generate_tet_mesh=False,
    )
    interior = domain.sample_interior(200, seed=7)
    assert interior.shape == (200, 3)
    assert np.all(domain.contains(interior))

    sdf_in = domain.signed_distance(interior)
    assert np.all(sdf_in <= 1e-6)

    outside = np.array([[0.5, 0.5, 0.5], [-0.5, -0.5, -0.5]])
    assert not np.any(domain.contains(outside))
    assert np.all(domain.signed_distance(outside) > 0.0)


def test_surface_and_adaptive_sampling():
    domain = load_and_prepare_geometry(
        blade_params=BladeParameters(n_span=16, n_profile=32, include_cooling_channels=True),
        generate_tet_mesh=False,
    )
    pts, normals, regs = domain.sample_surface(100, region=BoundaryRegion.LEADING_EDGE, seed=11)
    assert pts.shape == (100, 3)
    assert normals.shape == (100, 3)
    assert np.all(regs == BoundaryRegion.LEADING_EDGE.value)
    norms = np.linalg.norm(normals, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    adaptive = domain.sample_adaptive(150, candidate_multiplier=3, seed=13)
    assert adaptive.shape == (150, 3)
    assert np.all(domain.contains(adaptive))


def test_coordinate_transform_roundtrip():
    domain = load_and_prepare_geometry(
        blade_params=BladeParameters(n_span=12, n_profile=24, include_cooling_channels=False),
        generate_tet_mesh=False,
    )
    pts = domain.sample_interior(50, seed=3)
    norm_pts = domain.transform.to_normalised(pts)
    assert np.all(norm_pts >= -1.0001) and np.all(norm_pts <= 1.0001)
    recovered = domain.transform.to_physical(norm_pts)
    assert np.allclose(pts, recovered, atol=1e-12)


@pytest.mark.parametrize("ext", [".stl", ".obj", ".vtk"])
def test_mesh_file_ingestion_roundtrip(tmp_path, ext):
    base = load_and_prepare_geometry(
        blade_params=BladeParameters(n_span=12, n_profile=24, include_cooling_channels=False),
        generate_tet_mesh=False,
    )
    out_file = tmp_path / f"blade{ext}"
    if ext == ".vtk":
        import meshio

        meshio.write(
            str(out_file),
            meshio.Mesh(points=base.mesh.vertices, cells=[("triangle", base.mesh.faces)]),
        )
    else:
        base.mesh.export(str(out_file))

    loaded = load_and_prepare_geometry(out_file, generate_tet_mesh=False)
    assert loaded.is_watertight is True
    assert loaded.metadata["is_synthetic"] is False
    assert np.isclose(loaded.volume, base.volume, rtol=1e-3)


def test_open_surface_rejected_if_unrepairable(tmp_path):
    # Create a single open triangle (cannot be repaired into a watertight volume)
    open_mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        faces=[[0, 1, 2]],
    )
    out_file = tmp_path / "open.stl"
    open_mesh.export(str(out_file))
    with pytest.raises(ValueError, match="not watertight"):
        load_and_prepare_geometry(out_file, generate_tet_mesh=False)
