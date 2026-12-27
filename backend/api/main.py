"""AeroTwin Production FastAPI Application."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid
import zlib

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import numpy as np
from pydantic import BaseModel, Field
import torch

from api.jobs import BoundedGPUJobManager
from api.security import (
    RateLimiter,
    authenticate_user,
    create_access_token,
    require_role,
    validate_mesh_upload,
)
from geometry.blade_generator import BladeParameters
from geometry.mesh_pipeline import load_and_prepare_geometry
from models.advanced_inverse import ParameterBound, estimate_uncertainty_ensemble
from models.advanced_pinn import AdvancedThermalPINN
from optimisation.device import get_device, hardware_information
from optimisation.gpu_scalability import batched_infer_with_oom_recovery
from physics.materials_library import DimensionlessScale, get_material, list_materials
from sensors.ingestion import SensorReadingInput, validate_and_calibrate_readings
from storage.db import MetadataStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("aerotwin.api")

BACKEND_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("AEROTWIN_DB_PATH", str(BACKEND_ROOT / "artefacts" / "aerotwin.db")))
ARTEFACT_DIR = Path(os.environ.get("AEROTWIN_ARTEFACT_DIR", str(BACKEND_ROOT / "artefacts")))
FRONTEND_DATA_DIR = BACKEND_ROOT.parent / "frontend" / "public" / "data"
CHECKPOINTS_DIR = BACKEND_ROOT / "checkpoints"

store = MetadataStore(DB_PATH, ARTEFACT_DIR)
job_manager = BoundedGPUJobManager(store)
rate_limiter = RateLimiter(max_requests=200, window_s=60)

app = FastAPI(
    title="AeroTwin Digital Twin API",
    version="2.0.0",
    description="Physics-Informed Neural Network Industrial Thermal Digital Twin Platform",
)

allowed_origins = os.environ.get(
    "AEROTWIN_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed_origins if o.strip()],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _rate_limit_and_log(request: Request, call_next):
    rate_limiter.check(request)
    response = await call_next(request)
    logger.info("%s %s -> %s", request.method, request.url.path, response.status_code)
    return response


# --- Pydantic Schemas ---


class LoginRequest(BaseModel):
    username: str
    password: str


class SyntheticGeometryRequest(BaseModel):
    name: str = "synthetic_turbine_blade"
    span_m: float = Field(default=0.12, gt=0.01, le=2.0)
    root_chord_m: float = Field(default=0.05, gt=0.005, le=1.0)
    tip_chord_m: float = Field(default=0.032, gt=0.005, le=1.0)
    twist_deg: float = Field(default=35.0, ge=0.0, le=90.0)
    include_cooling_channels: bool = True


class SimulationCreateRequest(BaseModel):
    geometry_id: str
    material_id: str = "inconel_718"
    t_init_k: float = Field(default=600.0, ge=200.0, le=2000.0)
    t_gas_k: float = Field(default=1150.0, ge=250.0, le=2200.0)
    t_coolant_k: float = Field(default=520.0, ge=200.0, le=1200.0)
    t_root_k: float = Field(default=650.0, ge=200.0, le=1500.0)
    duration_s: float = Field(default=10.0, gt=0.0, le=3600.0)
    arch: str = "resnet"
    width: int = Field(default=48, ge=16, le=256)
    depth: int = Field(default=3, ge=2, le=10)
    epochs: int = Field(default=60, ge=5, le=20000)
    n_collocation: int = Field(default=512, ge=64, le=100000)


class PredictRequest(BaseModel):
    coordinates: List[List[float]]  # [[x_m, y_m, z_m, t_s], ...]


class TrainingStartRequest(BaseModel):
    simulation_id: str


class InverseDiscoverRequest(BaseModel):
    material_id: str = "inconel_718"
    true_conductivity_ref: float = Field(default=15.0, gt=0.1, le=500.0)
    init_guess_k: float = Field(default=10.0, gt=0.1, le=500.0)
    min_k: float = Field(default=2.0, gt=0.05)
    max_k: float = Field(default=50.0, gt=1.0)
    noise_std_k: float = Field(default=1.0, ge=0.0, le=50.0)
    n_ensemble_runs: int = Field(default=2, ge=1, le=10)
    epochs: int = Field(default=40, ge=10, le=1000)


class SensorPointIn(BaseModel):
    sensor_id: str
    timestamp_s: float = Field(ge=0.0)
    x: float
    y: float
    z: float
    observed_k: Optional[float] = None
    calibration_offset_k: float = 0.0
    calibration_gain: float = 1.0


class SensorIngestRequest(BaseModel):
    simulation_id: str
    stream_type: str = "synthetic_stream"
    anomaly_threshold_k: float = Field(default=25.0, gt=0.0)
    hotspot_threshold_k: float = Field(default=1100.0, gt=200.0)
    readings: List[SensorPointIn]


# --- Endpoints ---


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": "aerotwin-api", "version": "2.0.0"}


@app.get("/api/hardware")
def hardware() -> Dict[str, Any]:
    return hardware_information()


@app.get("/api/materials")
def materials() -> Dict[str, Any]:
    return {"materials": list_materials()}


@app.post("/api/auth/login")
def login(req: LoginRequest) -> Dict[str, Any]:
    user = authenticate_user(req.username, req.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_access_token(user["username"], user["role"])
    return {"access_token": token, "token_type": "bearer", "role": user["role"]}


@app.post("/api/geometry/synthetic")
def create_synthetic_geometry(
    req: SyntheticGeometryRequest,
    _user=Depends(require_role(["engineer", "admin"])),
) -> Dict[str, Any]:
    geo_id = f"geo_{uuid.uuid4().hex[:10]}"
    domain = load_and_prepare_geometry(
        blade_params=BladeParameters(
            span=req.span_m,
            root_chord=req.root_chord_m,
            tip_chord=req.tip_chord_m,
            twist_deg=req.twist_deg,
            include_cooling_channels=req.include_cooling_channels,
            n_span=20,
            n_profile=32,
        ),
        generate_tet_mesh=False,
    )
    mesh_path = ARTEFACT_DIR / f"{geo_id}.stl"
    domain.mesh.export(str(mesh_path))
    summary = domain.summary()
    store.save_geometry(geo_id, req.name, True, summary, mesh_path)
    return {"geometry_id": geo_id, "summary": summary}


@app.post("/api/geometry/upload")
async def upload_geometry(
    file: UploadFile = File(...),
    unit_scale: float = Query(default=1.0, gt=0.0),
    _user=Depends(require_role(["engineer", "admin"])),
) -> Dict[str, Any]:
    content = await file.read()
    ext = validate_mesh_upload(file.filename or "mesh.stl", len(content))
    geo_id = f"geo_{uuid.uuid4().hex[:10]}"
    raw_path = ARTEFACT_DIR / f"{geo_id}{ext}"
    raw_path.write_bytes(content)

    try:
        domain = load_and_prepare_geometry(raw_path, unit_scale=unit_scale, generate_tet_mesh=False)
    except Exception as exc:
        raw_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid geometry: {exc}") from exc

    summary = domain.summary()
    store.save_geometry(geo_id, file.filename or geo_id, False, summary, raw_path)
    return {"geometry_id": geo_id, "summary": summary}


@app.get("/api/geometry/{geometry_id}")
def get_geometry(geometry_id: str) -> Dict[str, Any]:
    geo = store.get_geometry(geometry_id)
    if geo is None:
        raise HTTPException(status_code=404, detail="Geometry not found")
    return geo


@app.post("/api/simulations")
def create_simulation(
    req: SimulationCreateRequest,
    _user=Depends(require_role(["engineer", "admin"])),
) -> Dict[str, Any]:
    if store.get_geometry(req.geometry_id) is None:
        raise HTTPException(status_code=404, detail="Geometry not found")
    try:
        get_material(req.material_id)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    sim_id = f"sim_{uuid.uuid4().hex[:10]}"
    store.save_simulation(sim_id, req.geometry_id, req.material_id, req.model_dump(), status="created")
    return {"simulation_id": sim_id, "status": "created"}


@app.get("/api/simulations")
def list_simulations() -> Dict[str, Any]:
    return {"simulations": store.list_simulations()}


@app.get("/api/simulations/{simulation_id}")
def get_simulation(simulation_id: str) -> Dict[str, Any]:
    sim = store.get_simulation(simulation_id)
    if sim is None:
        raise HTTPException(status_code=404, detail="Simulation not found")
    return sim


@app.post("/api/training/start")
def start_training(
    req: TrainingStartRequest,
    _user=Depends(require_role(["engineer", "admin"])),
) -> Dict[str, Any]:
    sim = store.get_simulation(req.simulation_id)
    if sim is None:
        raise HTTPException(status_code=404, detail="Simulation not found")
    geo = store.get_geometry(sim["geometry_id"])
    cfg = sim["config"]

    job_id = job_manager.submit_training_job(
        simulation_id=req.simulation_id,
        geometry_path=geo["mesh_path"] if geo else None,
        material_id=sim["material_id"],
        arch=cfg.get("arch", "resnet"),
        width=cfg.get("width", 48),
        depth=cfg.get("depth", 3),
        epochs=cfg.get("epochs", 60),
        n_collocation=cfg.get("n_collocation", 512),
        t_init_k=cfg.get("t_init_k", 600.0),
        t_gas_k=cfg.get("t_gas_k", 1150.0),
        t_coolant_k=cfg.get("t_coolant_k", 520.0),
        t_root_k=cfg.get("t_root_k", 650.0),
        duration_s=cfg.get("duration_s", 10.0),
    )
    return {"job_id": job_id, "simulation_id": req.simulation_id, "status": "queued"}


@app.get("/api/training/{job_id}/status")
def training_status(job_id: str) -> Dict[str, Any]:
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/training/{job_id}/stream")
async def stream_training_progress(job_id: str):
    async def event_gen():
        for _ in range(120):
            job = store.get_job(job_id)
            if job is None:
                yield f"data: {json.dumps({'error': 'Job not found'})}\n\n"
                return
            yield f"data: {json.dumps(job)}\n\n"
            if job["status"] in {"completed", "failed", "cancelled"}:
                return
            await asyncio.sleep(0.25)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/api/training/{job_id}/cancel")
def cancel_training(
    job_id: str,
    _user=Depends(require_role(["engineer", "admin"])),
) -> Dict[str, Any]:
    ok = job_manager.cancel_job(job_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job_id": job_id, "cancelled": True}


@app.post("/api/simulations/{simulation_id}/predict")
def predict_simulation(simulation_id: str, req: PredictRequest) -> Dict[str, Any]:
    sim = store.get_simulation(simulation_id)
    if sim is None:
        raise HTTPException(status_code=404, detail="Simulation not found")
    if not sim.get("checkpoint_path") or not Path(sim["checkpoint_path"]).exists():
        raise HTTPException(status_code=400, detail="Simulation has no trained checkpoint yet")

    geo = store.get_geometry(sim["geometry_id"])
    transform_info = geo["summary"]["transform"]
    center = np.asarray(transform_info["center_m"], dtype=np.float32)
    half_extent = float(transform_info["half_extent_m"])

    cfg = sim["config"]
    coords_phys = np.asarray(req.coordinates, dtype=np.float32)
    if coords_phys.ndim != 2 or coords_phys.shape[1] != 4:
        raise HTTPException(status_code=400, detail="Coordinates must have shape (N, 4)")

    coords_norm = np.empty_like(coords_phys)
    coords_norm[:, :3] = (coords_phys[:, :3] - center) / half_extent
    coords_norm[:, 3] = coords_phys[:, 3] / max(float(cfg.get("duration_s", 10.0)), 1e-6)

    scale = DimensionlessScale(
        length_scale_m=half_extent,
        time_scale_s=float(cfg.get("duration_s", 10.0)),
        t_ref_k=300.0,
        t_scale_k=max(float(cfg.get("t_gas_k", 1150.0)) - 300.0, 200.0),
    )
    device = get_device()
    model = AdvancedThermalPINN(
        width=cfg.get("width", 48),
        depth=cfg.get("depth", 3),
        arch=cfg.get("arch", "resnet"),
        hard_ic_theta=scale.to_dimensionless_temp(cfg.get("t_init_k", 600.0)),
    )
    ckpt = torch.load(sim["checkpoint_path"], map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    theta_pred, stats = batched_infer_with_oom_recovery(model, coords_norm, device=device)
    temps_k = scale.to_physical_temp(theta_pred).ravel().tolist()
    return {"temperatures_k": temps_k, "inference_stats": stats}


@app.get("/api/simulations/{simulation_id}/field")
def get_simulation_field(
    simulation_id: str,
    format: str = Query(default="json", pattern="^(json|binary)$"),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20000, ge=1, le=200000),
):
    sim = store.get_simulation(simulation_id)
    if sim is None:
        raise HTTPException(status_code=404, detail="Simulation not found")
    if not sim.get("field_path") or not Path(sim["field_path"]).exists():
        raise HTTPException(status_code=400, detail="Thermal field not yet generated")

    data = np.load(sim["field_path"])
    temps = data["temperatures_k"].astype(np.float32)

    if format == "binary":
        compressed = zlib.compress(temps.tobytes())
        return Response(
            content=compressed,
            media_type="application/octet-stream",
            headers={
                "X-Array-Dtype": "float32",
                "X-Array-Length": str(len(temps)),
                "X-Compression": "zlib",
            },
        )

    verts = data["vertices_m"]
    faces = data["faces"]
    end = min(offset + limit, len(temps))
    return {
        "simulation_id": simulation_id,
        "total_vertices": int(len(temps)),
        "offset": offset,
        "limit": limit,
        "vertices_m": verts[offset:end].tolist(),
        "temperatures_k": temps[offset:end].tolist(),
        "faces": faces.tolist() if offset == 0 else [],
    }


@app.post("/api/inverse/discover")
def run_inverse_discovery(
    req: InverseDiscoverRequest,
    _user=Depends(require_role(["engineer", "admin"])),
) -> Dict[str, Any]:
    mat = get_material(req.material_id)
    scale = DimensionlessScale(length_scale_m=0.05, time_scale_s=10.0, t_ref_k=300.0, t_scale_k=200.0)
    rng = np.random.default_rng(42)
    x_s_np = rng.uniform(0.1, 0.9, size=(32, 4)).astype(np.float32)
    alpha_true = req.true_conductivity_ref / (mat.density * mat.specific_heat_ref)
    x_p = x_s_np[:, 0] * scale.length_scale_m
    t_p = x_s_np[:, 3] * scale.time_scale_s
    t_clean = scale.t_ref_k + scale.t_scale_k * np.exp(
        -alpha_true * (np.pi / scale.length_scale_m) ** 2 * t_p
    ) * np.sin(np.pi * x_p / scale.length_scale_m)
    t_noisy = t_clean + rng.normal(0.0, req.noise_std_k, size=t_clean.shape)

    x_s = torch.tensor(x_s_np, dtype=torch.float32)
    theta_s = torch.tensor(scale.to_dimensionless_temp(t_noisy), dtype=torch.float32).unsqueeze(-1)
    x_pde = torch.rand(64, 4)

    uq = estimate_uncertainty_ensemble(
        x_pde=x_pde,
        x_sensor=x_s,
        theta_sensor=theta_s,
        material=mat,
        scale=scale,
        param_specs=[
            ParameterBound("conductivity", req.init_guess_k, req.min_k, req.max_k)
        ],
        n_runs=req.n_ensemble_runs,
        epochs=req.epochs,
    )
    return {
        "material_id": req.material_id,
        "true_reference_w_m_k": req.true_conductivity_ref,
        "uncertainty_summary": uq["parameters"],
        "n_ensemble_runs": uq["n_runs"],
    }


@app.post("/api/sensors/ingest")
def ingest_sensors(req: SensorIngestRequest) -> Dict[str, Any]:
    sim = store.get_simulation(req.simulation_id)
    if sim is None:
        raise HTTPException(status_code=404, detail="Simulation not found")
    inputs = [SensorReadingInput(**r.model_dump()) for r in req.readings]
    # Use mean simulation temperature as baseline prediction if field is available
    mean_pred = sim.get("metrics", {}).get("t_mean_k")
    preds = [mean_pred for _ in inputs] if mean_pred is not None else None
    result = validate_and_calibrate_readings(
        inputs,
        stream_type=req.stream_type,
        predicted_k_list=preds,
        anomaly_threshold_k=req.anomaly_threshold_k,
        hotspot_threshold_k=req.hotspot_threshold_k,
    )
    rows = [{"simulation_id": req.simulation_id, **r} for r in result["readings"]]
    store.insert_sensor_readings(rows)
    return result


@app.get("/api/sensors/{simulation_id}/monitor")
def monitor_sensors(simulation_id: str) -> Dict[str, Any]:
    rows = store.get_sensor_readings(simulation_id)
    return {
        "simulation_id": simulation_id,
        "is_physical_asset_connected": False,
        "count": len(rows),
        "readings": rows,
    }


@app.get("/api/benchmarks")
def get_benchmarks() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if FRONTEND_DATA_DIR.exists():
        for name in ["gpu_benchmark.json", "solver_benchmark.json", "inverse_metrics.json"]:
            p = FRONTEND_DATA_DIR / name
            if p.exists():
                out[name.replace(".json", "")] = json.loads(p.read_text(encoding="utf-8"))
    return out


@app.get("/api/models")
def list_models() -> Dict[str, Any]:
    ckpts = []
    for folder in [CHECKPOINTS_DIR, ARTEFACT_DIR]:
        if folder.exists():
            for p in sorted(folder.glob("*.pth")):
                ckpts.append({"name": p.name, "size_bytes": p.stat().st_size, "path": str(p)})
    return {"models": ckpts}


@app.get("/api/reports/{simulation_id}")
def get_report(simulation_id: str) -> Dict[str, Any]:
    sim = store.get_simulation(simulation_id)
    if sim is None:
        raise HTTPException(status_code=404, detail="Simulation not found")
    geo = store.get_geometry(sim["geometry_id"])
    return {
        "simulation": sim,
        "geometry": geo["summary"] if geo else None,
        "hardware": hardware_information(),
        "limitations": [
            "Thermal conduction & boundary heat transfer only; no thermoelastic stress.",
            "No full fluid-flow CFD solver; convection uses prescribed heat transfer coefficients.",
        ],
    }
