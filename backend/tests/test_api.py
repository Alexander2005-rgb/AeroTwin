"""End-to-end tests for Phase 7, 9, and 10 FastAPI backend, sensors, and security."""

from __future__ import annotations

import time
import zlib

from fastapi.testclient import TestClient
import numpy as np

from api.main import app
from api.security import create_access_token, hash_password, verify_password

client = TestClient(app)


def test_health_hardware_materials_models_benchmarks():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    hw = client.get("/api/hardware")
    assert hw.status_code == 200
    assert "pytorch_version" in hw.json()

    mats = client.get("/api/materials")
    assert mats.status_code == 200
    assert "inconel_718" in mats.json()["materials"]

    models = client.get("/api/models")
    assert models.status_code == 200
    assert isinstance(models.json()["models"], list)

    bm = client.get("/api/benchmarks")
    assert bm.status_code == 200


def test_password_hashing_and_login_rbac():
    h = hash_password("secret123")
    assert verify_password("secret123", h) is True
    assert verify_password("wrong", h) is False

    resp = client.post("/api/auth/login", json={"username": "engineer", "password": "aerotwin-engineer"})
    assert resp.status_code == 200
    token = resp.json()["access_token"]
    assert token

    # Viewer token cannot create synthetic geometry
    viewer_token = create_access_token("viewer", "viewer")
    denied = client.post(
        "/api/geometry/synthetic",
        json={"name": "denied_blade"},
        headers={"Authorization": f"Bearer {viewer_token}"},
    )
    assert denied.status_code == 403


def test_cors_preflight_allows_local_dev_ports():
    res = client.options(
        "/api/health",
        headers={
            "Origin": "http://localhost:5174",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "http://localhost:5174"


def test_end_to_end_simulation_training_field_and_sensors():
    # 1. Generate synthetic blade geometry
    geo_res = client.post("/api/geometry/synthetic", json={"name": "e2e_blade"})
    assert geo_res.status_code == 200
    geo_id = geo_res.json()["geometry_id"]

    # 2. Create simulation
    sim_res = client.post(
        "/api/simulations",
        json={
            "geometry_id": geo_id,
            "material_id": "inconel_718",
            "epochs": 8,
            "n_collocation": 64,
        },
    )
    assert sim_res.status_code == 200
    sim_id = sim_res.json()["simulation_id"]

    # 3. Start background training job
    job_res = client.post("/api/training/start", json={"simulation_id": sim_id})
    assert job_res.status_code == 200
    job_id = job_res.json()["job_id"]

    # Poll until completed (bounded timeout)
    status = "queued"
    for _ in range(150):
        st = client.get(f"/api/training/{job_id}/status").json()
        status = st["status"]
        if status in {"completed", "failed"}:
            break
        time.sleep(0.2)
    assert status == "completed"

    # 4. Compressed binary thermal field delivery
    bin_resp = client.get(f"/api/simulations/{sim_id}/field?format=binary")
    assert bin_resp.status_code == 200
    arr = np.frombuffer(zlib.decompress(bin_resp.content), dtype=np.float32)
    assert len(arr) > 0

    # 5. Predict at arbitrary physical coordinates
    pred_resp = client.post(
        f"/api/simulations/{sim_id}/predict",
        json={"coordinates": [[0.0, 0.0, 0.05, 5.0], [0.01, 0.002, 0.08, 10.0]]},
    )
    assert pred_resp.status_code == 200
    assert len(pred_resp.json()["temperatures_k"]) == 2

    # 6. Sensor ingestion + anomaly monitoring
    s_resp = client.post(
        "/api/sensors/ingest",
        json={
            "simulation_id": sim_id,
            "stream_type": "synthetic_stream",
            "anomaly_threshold_k": 20.0,
            "hotspot_threshold_k": 1100.0,
            "readings": [
                {"sensor_id": "TC-01", "timestamp_s": 0.0, "x": 0.0, "y": 0.0, "z": 0.02, "observed_k": 610.0},
                {"sensor_id": "TC-02", "timestamp_s": 1.0, "x": 0.01, "y": 0.0, "z": 0.06, "observed_k": 1150.0},
            ],
        },
    )
    assert s_resp.status_code == 200
    assert s_resp.json()["is_physical_asset_connected"] is False
    assert any(a["type"] == "hotspot_alert" for a in s_resp.json()["alerts"])

    # 7. Scientific report
    rep = client.get(f"/api/reports/{sim_id}")
    assert rep.status_code == 200
    assert rep.json()["simulation"]["status"] == "completed"
