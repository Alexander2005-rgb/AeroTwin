"""Phase 9: Digital Twin sensor ingestion, validation, and anomaly monitoring.

All synthetic and replayed sensor streams are explicitly labelled.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


@dataclass
class SensorReadingInput:
    sensor_id: str
    timestamp_s: float
    x: float
    y: float
    z: float
    observed_k: Optional[float]
    calibration_offset_k: float = 0.0
    calibration_gain: float = 1.0


def validate_and_calibrate_readings(
    readings: List[SensorReadingInput],
    stream_type: str,
    predicted_k_list: Optional[List[Optional[float]]] = None,
    valid_range_k: tuple[float, float] = (200.0, 2200.0),
    anomaly_threshold_k: float = 25.0,
    hotspot_threshold_k: float = 1100.0,
) -> Dict:
    """Validate timestamps/ranges, apply calibration, and detect anomalies/hotspots."""
    if stream_type not in {"csv_replay", "synthetic_stream", "rest_ingestion"}:
        raise ValueError(f"Invalid stream_type '{stream_type}'")

    processed: List[Dict] = []
    alerts: List[Dict] = []
    prev_ts: Dict[str, float] = {}
    deviations: List[float] = []

    for idx, r in enumerate(readings):
        if r.timestamp_s < 0 or math.isnan(r.timestamp_s):
            raise ValueError(f"Invalid timestamp {r.timestamp_s} for sensor {r.sensor_id}")
        if r.sensor_id in prev_ts and r.timestamp_s < prev_ts[r.sensor_id]:
            raise ValueError(f"Non-monotonic timestamp for sensor {r.sensor_id}")
        prev_ts[r.sensor_id] = r.timestamp_s

        pred_k = predicted_k_list[idx] if predicted_k_list is not None else None

        if r.observed_k is None or math.isnan(r.observed_k):
            quality = "missing"
            cal_obs = None
            dev = None
        else:
            cal_obs = float(r.observed_k * r.calibration_gain + r.calibration_offset_k)
            if not (valid_range_k[0] <= cal_obs <= valid_range_k[1]):
                quality = "out_of_range"
            else:
                quality = "ok"

            dev = abs(cal_obs - pred_k) if pred_k is not None else None
            if dev is not None:
                deviations.append(dev)
                if dev > anomaly_threshold_k:
                    alerts.append(
                        {
                            "type": "prediction_deviation",
                            "sensor_id": r.sensor_id,
                            "timestamp_s": r.timestamp_s,
                            "deviation_k": dev,
                            "message": f"Deviation {dev:.1f} K exceeds {anomaly_threshold_k:.1f} K",
                        }
                    )
            if cal_obs > hotspot_threshold_k:
                alerts.append(
                    {
                        "type": "hotspot_alert",
                        "sensor_id": r.sensor_id,
                        "timestamp_s": r.timestamp_s,
                        "observed_k": cal_obs,
                        "message": f"Hotspot {cal_obs:.1f} K exceeds {hotspot_threshold_k:.1f} K",
                    }
                )

        processed.append(
            {
                "sensor_id": r.sensor_id,
                "stream_type": stream_type,
                "is_physical_asset": False,
                "timestamp_s": r.timestamp_s,
                "x": r.x,
                "y": r.y,
                "z": r.z,
                "observed_k": cal_obs,
                "predicted_k": pred_k,
                "deviation_k": dev,
                "quality": quality,
            }
        )

    mean_dev = float(np.mean(deviations)) if deviations else 0.0
    return {
        "stream_type": stream_type,
        "is_physical_asset_connected": False,
        "count": len(processed),
        "mean_deviation_k": mean_dev,
        "calibration_recommended": mean_dev > anomaly_threshold_k,
        "alerts": alerts,
        "readings": processed,
    }


def replay_csv_stream(csv_path: str | Path) -> List[SensorReadingInput]:
    """Load sensor stream from CSV and return validated SensorReadingInput records."""
    p = Path(csv_path)
    out: List[SensorReadingInput] = []
    with p.open("r", encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            raw_t = row.get("T_K", row.get("T", ""))
            obs = float(raw_t) if raw_t not in {"", "nan", "NaN", "null"} else None
            out.append(
                SensorReadingInput(
                    sensor_id=row.get("sensor_id", f"S_{idx}"),
                    timestamp_s=float(row.get("t", 0.0)),
                    x=float(row.get("x", 0.0)),
                    y=float(row.get("y", 0.0)),
                    z=float(row.get("z", 0.0)),
                    observed_k=obs,
                )
            )
    return out
