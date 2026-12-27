"""SQLite metadata persistence and artefact storage helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class MetadataStore:
    """Thread-safe SQLite store for geometries, simulations, jobs, and sensors."""

    def __init__(self, db_path: str | Path, artefact_dir: str | Path) -> None:
        self.db_path = Path(db_path)
        self.artefact_dir = Path(artefact_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.artefact_dir.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS geometries (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    is_synthetic INTEGER NOT NULL,
                    summary_json TEXT NOT NULL,
                    mesh_path TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS simulations (
                    id TEXT PRIMARY KEY,
                    geometry_id TEXT NOT NULL,
                    material_id TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    checkpoint_path TEXT,
                    field_path TEXT,
                    metrics_json TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    simulation_id TEXT,
                    job_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress REAL NOT NULL,
                    metrics_json TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sensor_readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    simulation_id TEXT NOT NULL,
                    sensor_id TEXT NOT NULL,
                    stream_type TEXT NOT NULL,
                    timestamp_s REAL NOT NULL,
                    x REAL NOT NULL,
                    y REAL NOT NULL,
                    z REAL NOT NULL,
                    observed_k REAL,
                    predicted_k REAL,
                    deviation_k REAL,
                    quality TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def save_geometry(
        self, geo_id: str, name: str, is_synthetic: bool, summary: Dict, mesh_path: Path
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO geometries (id, name, is_synthetic, summary_json, mesh_path, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (geo_id, name, int(is_synthetic), json.dumps(summary), str(mesh_path), utc_now_iso()),
            )

    def get_geometry(self, geo_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM geometries WHERE id = ?", (geo_id,)).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "is_synthetic": bool(row["is_synthetic"]),
            "summary": json.loads(row["summary_json"]),
            "mesh_path": row["mesh_path"],
            "created_at": row["created_at"],
        }

    def save_simulation(
        self,
        sim_id: str,
        geometry_id: str,
        material_id: str,
        config: Dict,
        status: str = "created",
        checkpoint_path: Optional[str] = None,
        field_path: Optional[str] = None,
        metrics: Optional[Dict] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO simulations "
                "(id, geometry_id, material_id, config_json, status, checkpoint_path, field_path, metrics_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sim_id,
                    geometry_id,
                    material_id,
                    json.dumps(config),
                    status,
                    checkpoint_path,
                    field_path,
                    json.dumps(metrics or {}),
                    utc_now_iso(),
                ),
            )

    def update_simulation_status(
        self,
        sim_id: str,
        status: str,
        checkpoint_path: Optional[str] = None,
        field_path: Optional[str] = None,
        metrics: Optional[Dict] = None,
    ) -> None:
        existing = self.get_simulation(sim_id)
        if existing is None:
            return
        with self._connect() as conn:
            conn.execute(
                "UPDATE simulations SET status=?, checkpoint_path=?, field_path=?, metrics_json=? WHERE id=?",
                (
                    status,
                    checkpoint_path or existing["checkpoint_path"],
                    field_path or existing["field_path"],
                    json.dumps(metrics if metrics is not None else existing["metrics"]),
                    sim_id,
                ),
            )

    def get_simulation(self, sim_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM simulations WHERE id = ?", (sim_id,)).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "geometry_id": row["geometry_id"],
            "material_id": row["material_id"],
            "config": json.loads(row["config_json"]),
            "status": row["status"],
            "checkpoint_path": row["checkpoint_path"],
            "field_path": row["field_path"],
            "metrics": json.loads(row["metrics_json"] or "{}"),
            "created_at": row["created_at"],
        }

    def list_simulations(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, geometry_id, material_id, status, metrics_json, created_at "
                "FROM simulations ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "geometry_id": r["geometry_id"],
                "material_id": r["material_id"],
                "status": r["status"],
                "metrics": json.loads(r["metrics_json"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def upsert_job(
        self,
        job_id: str,
        simulation_id: Optional[str],
        job_type: str,
        status: str,
        progress: float,
        metrics: Optional[Dict] = None,
        error: Optional[str] = None,
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            existing = conn.execute("SELECT created_at FROM jobs WHERE id = ?", (job_id,)).fetchone()
            created = existing["created_at"] if existing else now
            conn.execute(
                "INSERT OR REPLACE INTO jobs "
                "(id, simulation_id, job_type, status, progress, metrics_json, error, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job_id,
                    simulation_id,
                    job_type,
                    status,
                    float(progress),
                    json.dumps(metrics or {}),
                    error,
                    created,
                    now,
                ),
            )

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "simulation_id": row["simulation_id"],
            "job_type": row["job_type"],
            "status": row["status"],
            "progress": row["progress"],
            "metrics": json.loads(row["metrics_json"] or "{}"),
            "error": row["error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def insert_sensor_readings(self, rows: List[Dict[str, Any]]) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.executemany(
                "INSERT INTO sensor_readings "
                "(simulation_id, sensor_id, stream_type, timestamp_s, x, y, z, observed_k, predicted_k, deviation_k, quality, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        r["simulation_id"],
                        r["sensor_id"],
                        r["stream_type"],
                        float(r["timestamp_s"]),
                        float(r["x"]),
                        float(r["y"]),
                        float(r["z"]),
                        r.get("observed_k"),
                        r.get("predicted_k"),
                        r.get("deviation_k"),
                        r["quality"],
                        now,
                    )
                    for r in rows
                ],
            )

    def get_sensor_readings(self, simulation_id: str, limit: int = 200) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sensor_readings WHERE simulation_id = ? ORDER BY timestamp_s ASC LIMIT ?",
                (simulation_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]
