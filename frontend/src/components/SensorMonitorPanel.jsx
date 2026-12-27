import { useState } from "react";
import { Radio, AlertTriangle } from "lucide-react";
import { api } from "../services/api";

export default function SensorMonitorPanel({ activeSimulationId }) {
  const [monitorData, setMonitorData] = useState(null);
  const [error, setError] = useState("");

  async function simulateSensorStream() {
    if (!activeSimulationId) {
      setError("Run or select a simulation first to ingest synthetic sensor observations.");
      return;
    }
    setError("");
    try {
      const res = await api.ingestSensors({
        simulation_id: activeSimulationId,
        stream_type: "synthetic_stream",
        anomaly_threshold_k: 25.0,
        hotspot_threshold_k: 1100.0,
        readings: [
          { sensor_id: "TC-LE-01", timestamp_s: 1.0, x: -0.02, y: 0.0, z: 0.06, observed_k: 1125.0 },
          { sensor_id: "TC-ROOT-02", timestamp_s: 1.0, x: 0.0, y: 0.0, z: 0.005, observed_k: 652.0 },
          { sensor_id: "TC-COOL-03", timestamp_s: 1.0, x: 0.0, y: 0.0, z: 0.05, observed_k: 560.0 },
        ],
      });
      setMonitorData(res);
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <section className="panel-card">
      <div className="panel-header">
        <Radio size={18} />
        <h3>Digital Twin Sensor Stream Monitor</h3>
        <span className="badge-synthetic">Synthetic / Replayed Stream (No Physical Asset Connected)</span>
      </div>

      <div className="sensor-actions">
        <button type="button" className="btn-primary" onClick={simulateSensorStream}>
          Ingest Synthetic Sensor Batch
        </button>
        {error && <span className="error-text">{error}</span>}
      </div>

      {monitorData && (
        <div className="sensor-results">
          <p>
            Mean Prediction Deviation: <strong>{monitorData.mean_deviation_k.toFixed(2)} K</strong> | Calibration
            Recommended: <strong>{monitorData.calibration_recommended ? "Yes" : "No"}</strong>
          </p>
          {monitorData.alerts?.length > 0 && (
            <div className="alerts-list">
              {monitorData.alerts.map((a, idx) => (
                <div key={idx} className="alert-item">
                  <AlertTriangle size={14} />
                  <span>
                    [{a.type}] {a.sensor_id}: {a.message}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
