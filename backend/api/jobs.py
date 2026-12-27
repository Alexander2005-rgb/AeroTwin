"""Bounded GPU job queue for background PINN training and simulation execution."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Dict, Optional
import uuid

import numpy as np
import torch

from geometry.mesh_pipeline import GeometryDomain, load_and_prepare_geometry
from models.advanced_pinn import AdvancedThermalPINN, PINNTrainer, TrainingConfig
from optimisation.device import get_device, hardware_information
from optimisation.gpu_scalability import batched_infer_with_oom_recovery
from physics.materials_library import DimensionlessScale, get_material
from physics.transient_heat import default_turbine_blade_bcs
from storage.db import MetadataStore


class BoundedGPUJobManager:
    """Single-worker bounded queue preventing concurrent GPU VRAM exhaustion."""

    def __init__(self, store: MetadataStore) -> None:
        self.store = store
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aerotwin-gpu")
        self._cancel_flags: Dict[str, threading.Event] = {}

    def submit_training_job(
        self,
        simulation_id: str,
        geometry_path: Optional[str],
        material_id: str,
        arch: str = "resnet",
        width: int = 48,
        depth: int = 3,
        epochs: int = 60,
        n_collocation: int = 512,
        t_init_k: float = 600.0,
        t_gas_k: float = 1150.0,
        t_coolant_k: float = 520.0,
        t_root_k: float = 650.0,
        duration_s: float = 10.0,
    ) -> str:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        cancel_event = threading.Event()
        self._cancel_flags[job_id] = cancel_event
        self.store.upsert_job(job_id, simulation_id, "pinn_training", "queued", 0.0)
        self.store.update_simulation_status(simulation_id, "queued")

        self.executor.submit(
            self._run_training,
            job_id,
            simulation_id,
            geometry_path,
            material_id,
            arch,
            width,
            depth,
            epochs,
            n_collocation,
            t_init_k,
            t_gas_k,
            t_coolant_k,
            t_root_k,
            duration_s,
            cancel_event,
        )
        return job_id

    def cancel_job(self, job_id: str) -> bool:
        ev = self._cancel_flags.get(job_id)
        if ev is None:
            return False
        ev.set()
        job = self.store.get_job(job_id)
        if job and job["status"] in {"queued", "running"}:
            self.store.upsert_job(
                job_id, job["simulation_id"], job["job_type"], "cancelled", job["progress"], job["metrics"]
            )
        return True

    def _run_training(
        self,
        job_id: str,
        simulation_id: str,
        geometry_path: Optional[str],
        material_id: str,
        arch: str,
        width: int,
        depth: int,
        epochs: int,
        n_collocation: int,
        t_init_k: float,
        t_gas_k: float,
        t_coolant_k: float,
        t_root_k: float,
        duration_s: float,
        cancel_event: threading.Event,
    ) -> None:
        try:
            self.store.upsert_job(job_id, simulation_id, "pinn_training", "running", 0.02)
            self.store.update_simulation_status(simulation_id, "running")

            domain: GeometryDomain = load_and_prepare_geometry(
                geometry_path if geometry_path and Path(geometry_path).exists() else None,
                generate_tet_mesh=False,
            )
            material = get_material(material_id)
            scale = DimensionlessScale(
                length_scale_m=domain.transform.half_extent,
                time_scale_s=duration_s,
                t_ref_k=300.0,
                t_scale_k=max(t_gas_k - 300.0, 200.0),
            )
            device = get_device()

            # Sample geometry-aware interior & boundary collocation points
            pts_phys = domain.sample_adaptive(n_collocation, candidate_multiplier=2, seed=42)
            pts_norm = domain.transform.to_normalised(pts_phys)
            t_col = np.random.default_rng(42).uniform(0.0, 1.0, size=(n_collocation, 1))
            x_pde = torch.tensor(np.hstack([pts_norm, t_col]), dtype=torch.float32, device=device)

            ic_phys = domain.sample_interior(max(64, n_collocation // 4), seed=43)
            ic_norm = domain.transform.to_normalised(ic_phys)
            x_ic_pts = torch.tensor(
                np.hstack([ic_norm, np.zeros((len(ic_norm), 1))]), dtype=torch.float32, device=device
            )
            theta_ic = torch.full(
                (len(ic_norm), 1), scale.to_dimensionless_temp(t_init_k), dtype=torch.float32, device=device
            )

            bcs = default_turbine_blade_bcs(
                gas_temp_k=t_gas_k, coolant_temp_k=t_coolant_k, root_temp_k=t_root_k
            )
            bc_batches = []
            for reg_name, spec in bcs.items():
                try:
                    from geometry.mesh_pipeline import BoundaryRegion

                    b_pts, b_nrm, _ = domain.sample_surface(
                        max(32, n_collocation // 8), region=BoundaryRegion(reg_name), seed=44
                    )
                    b_norm = domain.transform.to_normalised(b_pts)
                    b_t = np.random.default_rng(44).uniform(0.0, 1.0, size=(len(b_norm), 1))
                    bc_batches.append(
                        (
                            torch.tensor(np.hstack([b_norm, b_t]), dtype=torch.float32, device=device),
                            torch.tensor(b_nrm, dtype=torch.float32, device=device),
                            spec,
                        )
                    )
                except ValueError:
                    continue

            model = AdvancedThermalPINN(
                width=width,
                depth=depth,
                arch=arch,
                hard_ic_theta=scale.to_dimensionless_temp(t_init_k),
                seed=42,
            )
            trainer = PINNTrainer(
                model,
                material,
                scale,
                TrainingConfig(epochs=epochs, early_stop_patience=max(epochs, 10)),
                device=device,
            )

            def on_epoch(ep: int, breakdown: Dict[str, float]) -> None:
                if cancel_event.is_set():
                    raise InterruptedError("Job cancelled by user")
                if ep % max(1, epochs // 10) == 0 or ep == epochs:
                    hw = hardware_information()
                    self.store.upsert_job(
                        job_id,
                        simulation_id,
                        "pinn_training",
                        "running",
                        min(0.95, ep / max(epochs, 1)),
                        metrics={"epoch": ep, "loss": breakdown, "hardware": hw},
                    )

            history = trainer.fit(
                x_pde=x_pde, x_ic=(x_ic_pts, theta_ic), bc_batches=bc_batches, progress_cb=on_epoch
            )

            ckpt_path = self.store.artefact_dir / f"{simulation_id}.pth"
            trainer.save_checkpoint(ckpt_path, extra={"geometry_summary": domain.summary()})

            # Evaluate temperature field on surface mesh vertices at t* = 1.0
            verts_norm = domain.transform.to_normalised(domain.mesh.vertices)
            coords_eval = np.hstack([verts_norm, np.ones((len(verts_norm), 1), dtype=np.float32)])
            theta_pred, infer_stats = batched_infer_with_oom_recovery(model, coords_eval, device=device)
            temps_k = scale.to_physical_temp(theta_pred).ravel().astype(np.float32)

            field_path = self.store.artefact_dir / f"{simulation_id}_field.npz"
            np.savez_compressed(
                field_path,
                vertices_m=domain.mesh.vertices.astype(np.float32),
                faces=domain.mesh.faces.astype(np.int32),
                temperatures_k=temps_k,
            )

            sim_metrics = {
                "final_loss": history[-1] if history else {},
                "t_min_k": float(np.min(temps_k)),
                "t_max_k": float(np.max(temps_k)),
                "t_mean_k": float(np.mean(temps_k)),
                "inference": infer_stats,
            }
            self.store.update_simulation_status(
                simulation_id,
                "completed",
                checkpoint_path=str(ckpt_path),
                field_path=str(field_path),
                metrics=sim_metrics,
            )
            self.store.upsert_job(
                job_id, simulation_id, "pinn_training", "completed", 1.0, metrics=sim_metrics
            )
        except InterruptedError:
            self.store.update_simulation_status(simulation_id, "cancelled")
        except Exception as exc:
            self.store.update_simulation_status(simulation_id, "failed", metrics={"error": str(exc)})
            self.store.upsert_job(
                job_id, simulation_id, "pinn_training", "failed", 0.0, error=str(exc)
            )
