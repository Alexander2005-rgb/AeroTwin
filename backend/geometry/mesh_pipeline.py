"""Geometry ingestion, validation, volumetric meshing, SDF, and collocation sampling."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import meshio
import numpy as np
from scipy.spatial import Delaunay
import trimesh

from geometry.blade_generator import BladeParameters, generate_synthetic_blade


class BoundaryRegion(str, Enum):
    """Named boundary regions of a turbine blade thermal domain."""

    BLADE_ROOT = "blade_root"
    BLADE_TIP = "blade_tip"
    LEADING_EDGE = "leading_edge"
    TRAILING_EDGE = "trailing_edge"
    PRESSURE_SURFACE = "pressure_surface"
    SUCTION_SURFACE = "suction_surface"
    COOLING_CHANNEL = "cooling_channel"


@dataclass
class CoordinateTransform:
    """Bidirectional affine mapping between physical meters and normalised [-1, 1]^3."""

    center: np.ndarray  # shape (3,)
    half_extent: float  # scalar isotropic scale so aspect ratio is preserved

    def to_normalised(self, pts_phys: np.ndarray) -> np.ndarray:
        return (pts_phys - self.center) / self.half_extent

    def to_physical(self, pts_norm: np.ndarray) -> np.ndarray:
        return pts_norm * self.half_extent + self.center

    def to_dict(self) -> Dict:
        return {
            "center_m": self.center.tolist(),
            "half_extent_m": float(self.half_extent),
        }


class GeometryDomain:
    """Validated volumetric 3D computational domain for a turbine blade."""

    def __init__(
        self,
        surface_mesh: trimesh.Trimesh,
        face_regions: np.ndarray,
        metadata: Dict,
        unit_scale: float = 1.0,
        generate_tet_mesh: bool = True,
        tet_interior_points: int = 400,
    ) -> None:
        self.metadata = dict(metadata)
        self.unit_scale = float(unit_scale)

        mesh = surface_mesh.copy()
        if unit_scale != 1.0:
            mesh.apply_scale(unit_scale)

        # Validate and repair surface mesh
        mesh.process(validate=True)
        mesh.merge_vertices()
        if not mesh.is_watertight:
            mesh.fill_holes()
            mesh.fix_normals()

        self.mesh = mesh
        self.face_regions = np.asarray(face_regions)
        if len(self.face_regions) != len(self.mesh.faces):
            # Reclassify if mesh repair changed face count
            self.face_regions = classify_blade_faces(self.mesh)

        self.is_watertight = bool(self.mesh.is_watertight)
        if not self.is_watertight:
            raise ValueError(
                "Surface mesh is not watertight after repair; cannot form a valid "
                "volumetric computational domain."
            )

        self.volume = float(abs(self.mesh.volume))
        self.surface_area = float(self.mesh.area)
        self.bounds = self.mesh.bounds.copy()  # (2, 3)

        center = 0.5 * (self.bounds[0] + self.bounds[1])
        half_extent = float(0.5 * np.max(self.bounds[1] - self.bounds[0]))
        self.transform = CoordinateTransform(center=center, half_extent=max(half_extent, 1e-9))

        self.tet_vertices: Optional[np.ndarray] = None
        self.tet_elements: Optional[np.ndarray] = None
        if generate_tet_mesh:
            self.tet_vertices, self.tet_elements = self._build_tetrahedral_mesh(
                n_interior=tet_interior_points
            )

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Return boolean mask (N,) True strictly inside the solid blade volume."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Expected points of shape (N, 3), got {pts.shape}")
        return np.asarray(self.mesh.contains(pts), dtype=bool)

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        """Return signed distance (N,): negative inside solid, positive outside."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Expected points of shape (N, 3), got {pts.shape}")
        _, distances, _ = trimesh.proximity.closest_point(self.mesh, pts)
        inside = self.contains(pts)
        return np.where(inside, -distances, distances)

    def _build_tetrahedral_mesh(
        self, n_interior: int = 400, seed: int = 42
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate a volumetric tetrahedral mesh using Delaunay + inside filtering."""
        interior = self.sample_interior(n_interior, seed=seed)
        verts = np.vstack([self.mesh.vertices, interior])
        tri = Delaunay(verts)
        simplices = tri.simplices

        centroids = verts[simplices].mean(axis=1)
        inside_mask = self.contains(centroids)
        valid_tets = simplices[inside_mask]

        # Filter degenerate zero-volume tetrahedra
        if len(valid_tets) > 0:
            v0 = verts[valid_tets[:, 0]]
            v1 = verts[valid_tets[:, 1]]
            v2 = verts[valid_tets[:, 2]]
            v3 = verts[valid_tets[:, 3]]
            det = np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0)
            valid_tets = valid_tets[np.abs(det) > 1e-15]

        return verts, valid_tets

    def sample_interior(self, n_points: int, seed: int = 42) -> np.ndarray:
        """Sample n_points uniformly inside the watertight blade volume."""
        rng = np.random.default_rng(seed)
        collected: list[np.ndarray] = []
        total = 0
        bmin, bmax = self.bounds[0], self.bounds[1]
        batch = max(n_points * 4, 1024)

        attempts = 0
        while total < n_points and attempts < 50:
            attempts += 1
            cand = rng.uniform(bmin, bmax, size=(batch, 3))
            mask = self.contains(cand)
            if np.any(mask):
                collected.append(cand[mask])
                total += int(np.sum(mask))

        if total < n_points:
            raise RuntimeError(
                f"Interior rejection sampling only found {total}/{n_points} points."
            )
        return np.vstack(collected)[:n_points]

    def sample_surface(
        self,
        n_points: int,
        region: Optional[BoundaryRegion] = None,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample surface points, outward normals, and region labels.

        Returns
        -------
        points : (n_points, 3) float64
        normals : (n_points, 3) float64
        regions : (n_points,) str
        """
        rng = np.random.default_rng(seed)
        if region is not None:
            face_mask = self.face_regions == region.value
            if not np.any(face_mask):
                raise ValueError(f"No faces found for boundary region '{region.value}'")
            face_indices_pool = np.where(face_mask)[0]
            areas = self.mesh.area_faces[face_indices_pool]
            probs = areas / np.sum(areas)
            chosen_faces = rng.choice(face_indices_pool, size=n_points, replace=True, p=probs)
        else:
            areas = self.mesh.area_faces
            probs = areas / np.sum(areas)
            chosen_faces = rng.choice(len(self.mesh.faces), size=n_points, replace=True, p=probs)

        # Uniform barycentric sampling on each chosen triangle
        tris = self.mesh.vertices[self.mesh.faces[chosen_faces]]
        r1 = np.sqrt(rng.random(n_points))[:, None]
        r2 = rng.random(n_points)[:, None]
        points = (1.0 - r1) * tris[:, 0] + r1 * (1.0 - r2) * tris[:, 1] + r1 * r2 * tris[:, 2]
        normals = self.mesh.face_normals[chosen_faces]
        regions = self.face_regions[chosen_faces]
        return points, normals, regions

    def sample_adaptive(
        self,
        n_points: int,
        candidate_multiplier: int = 4,
        focus_regions: Sequence[BoundaryRegion] = (
            BoundaryRegion.LEADING_EDGE,
            BoundaryRegion.TRAILING_EDGE,
            BoundaryRegion.COOLING_CHANNEL,
        ),
        residual_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        seed: int = 42,
    ) -> np.ndarray:
        """Geometry-aware adaptive interior sampling biased toward high-curvature/residual zones."""
        rng = np.random.default_rng(seed)
        candidates = self.sample_interior(n_points * candidate_multiplier, seed=seed)

        if residual_fn is not None:
            weights = np.abs(np.asarray(residual_fn(candidates), dtype=np.float64)).ravel()
        else:
            # Distance to focus boundary regions (smaller distance -> higher weight)
            focus_vals = {r.value for r in focus_regions}
            focus_mask = np.isin(self.face_regions, list(focus_vals))
            if np.any(focus_mask):
                focus_centers = self.mesh.triangles_center[focus_mask]
                # Compute min distance to focus face centers in chunks
                min_dists = np.empty(len(candidates), dtype=np.float64)
                chunk = 2000
                for start in range(0, len(candidates), chunk):
                    end = min(start + chunk, len(candidates))
                    diff = candidates[start:end, None, :] - focus_centers[None, :, :]
                    d2 = np.sum(diff * diff, axis=-1)
                    min_dists[start:end] = np.sqrt(np.min(d2, axis=1))
                char_len = max(self.transform.half_extent * 0.1, 1e-5)
                weights = 1.0 / (min_dists + char_len)
            else:
                weights = np.ones(len(candidates), dtype=np.float64)

        weights = np.maximum(weights, 1e-12)
        probs = weights / np.sum(weights)
        idx = rng.choice(len(candidates), size=n_points, replace=False, p=probs)
        return candidates[idx]

    def summary(self) -> Dict:
        """Return a JSON-serialisable summary of the validated domain."""
        unique, counts = np.unique(self.face_regions, return_counts=True)
        region_counts = {str(k): int(v) for k, v in zip(unique, counts)}
        return {
            "is_watertight": self.is_watertight,
            "volume_m3": self.volume,
            "surface_area_m2": self.surface_area,
            "n_vertices": int(len(self.mesh.vertices)),
            "n_faces": int(len(self.mesh.faces)),
            "n_tetrahedra": int(len(self.tet_elements)) if self.tet_elements is not None else 0,
            "bounds_min_m": self.bounds[0].tolist(),
            "bounds_max_m": self.bounds[1].tolist(),
            "transform": self.transform.to_dict(),
            "boundary_regions": region_counts,
            "metadata": self.metadata,
        }


def classify_blade_faces(
    mesh: trimesh.Trimesh,
    is_cooling_face: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Classify each surface triangle into a semantic turbine blade BoundaryRegion."""
    centers = mesh.triangles_center
    normals = mesh.face_normals
    bmin, bmax = mesh.bounds[0], mesh.bounds[1]
    span_len = max(float(bmax[2] - bmin[2]), 1e-9)
    chord_min, chord_max = float(bmin[0]), float(bmax[0])
    chord_len = max(chord_max - chord_min, 1e-9)

    regions = np.full(len(mesh.faces), BoundaryRegion.SUCTION_SURFACE.value, dtype=object)

    z_rel = (centers[:, 2] - bmin[2]) / span_len
    x_rel = (centers[:, 0] - chord_min) / chord_len

    # Root and tip caps
    root_mask = (z_rel < 0.03) & (normals[:, 2] < -0.7)
    tip_mask = (z_rel > 0.97) & (normals[:, 2] > 0.7)

    # Leading edge (x_rel < 0.15) and trailing edge (x_rel > 0.85)
    le_mask = (x_rel < 0.15) & (~root_mask) & (~tip_mask)
    te_mask = (x_rel > 0.85) & (~root_mask) & (~tip_mask)

    # Pressure (-y normal) vs Suction (+y normal)
    pressure_mask = (normals[:, 1] < 0.0) & (~root_mask) & (~tip_mask) & (~le_mask) & (~te_mask)
    suction_mask = (normals[:, 1] >= 0.0) & (~root_mask) & (~tip_mask) & (~le_mask) & (~te_mask)

    regions[suction_mask] = BoundaryRegion.SUCTION_SURFACE.value
    regions[pressure_mask] = BoundaryRegion.PRESSURE_SURFACE.value
    regions[le_mask] = BoundaryRegion.LEADING_EDGE.value
    regions[te_mask] = BoundaryRegion.TRAILING_EDGE.value
    regions[root_mask] = BoundaryRegion.BLADE_ROOT.value
    regions[tip_mask] = BoundaryRegion.BLADE_TIP.value

    if is_cooling_face is not None and len(is_cooling_face) == len(mesh.faces):
        regions[np.asarray(is_cooling_face, dtype=bool)] = BoundaryRegion.COOLING_CHANNEL.value

    return regions


def load_and_prepare_geometry(
    file_path: Optional[str | Path] = None,
    unit_scale: float = 1.0,
    blade_params: Optional[BladeParameters] = None,
    generate_tet_mesh: bool = True,
    tet_interior_points: int = 400,
) -> GeometryDomain:
    """Load STL, OBJ, VTK (or STEP if converter installed), or build synthetic blade."""
    if file_path is None:
        mesh, is_cooling, meta = generate_synthetic_blade(blade_params)
        regions = classify_blade_faces(mesh, is_cooling_face=is_cooling)
        return GeometryDomain(
            surface_mesh=mesh,
            face_regions=regions,
            metadata=meta,
            unit_scale=unit_scale,
            generate_tet_mesh=generate_tet_mesh,
            tet_interior_points=tet_interior_points,
        )

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Geometry file not found: {path}")

    suffix = path.suffix.lower()
    if suffix in {".step", ".stp"}:
        try:
            import gmsh  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "STEP (.step/.stp) ingestion requires 'gmsh' or OpenCASCADE (OCP/CadQuery). "
                "Install gmsh (`pip install gmsh`) or convert the CAD model to STL/OBJ/VTK."
            ) from exc
        gmsh.initialize()
        try:
            gmsh.open(str(path))
            gmsh.model.mesh.generate(2)
            node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
            verts = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)
            _, elem_tags, elem_nodes = gmsh.model.mesh.getElements(dim=2)
            tag_to_idx = {int(t): idx for idx, t in enumerate(node_tags)}
            tris = []
            for nodes in elem_nodes:
                arr = np.asarray(nodes, dtype=np.int64).reshape(-1, 3)
                for tri in arr:
                    tris.append([tag_to_idx[int(t)] for t in tri])
            mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(tris, dtype=np.int64))
        finally:
            gmsh.finalize()
    elif suffix == ".vtk":
        m = meshio.read(str(path))
        tris = None
        for cell_block in m.cells:
            if cell_block.type == "triangle":
                tris = cell_block.data
                break
        if tris is None:
            raise ValueError(f"VTK file {path} contains no triangle surface cells.")
        mesh = trimesh.Trimesh(vertices=m.points[:, :3], faces=tris)
    elif suffix in {".stl", ".obj", ".ply"}:
        loaded = trimesh.load(str(path), force="mesh")
        if isinstance(loaded, trimesh.Scene):
            mesh = loaded.dump(concatenate=True)
        else:
            mesh = loaded
    else:
        raise ValueError(
            f"Unsupported geometry format '{suffix}'. Supported: .stl, .obj, .vtk, .ply, .step/.stp"
        )

    regions = classify_blade_faces(mesh)
    meta = {
        "is_synthetic": False,
        "provenance": f"file:{path.name}",
        "units": "meters",
        "unit_scale_applied": unit_scale,
    }
    return GeometryDomain(
        surface_mesh=mesh,
        face_regions=regions,
        metadata=meta,
        unit_scale=unit_scale,
        generate_tet_mesh=generate_tet_mesh,
        tet_interior_points=tet_interior_points,
    )
