import { useState, useEffect } from "react";
import { Play, Upload, Cpu } from "lucide-react";
import { api } from "../services/api";

export default function SimulationConfigPanel({ onSimulationComplete }) {
  const [materials, setMaterials] = useState({});
  const [materialId, setMaterialId] = useState("inconel_718");
  const [arch, setArch] = useState("resnet");
  const [tInitK, setTInitK] = useState(600);
  const [tGasK, setTGasK] = useState(1150);
  const [tCoolantK, setTCoolantK] = useState(520);
  const [tRootK, setTRootK] = useState(650);
  const [durationS, setDurationS] = useState(10);
  const [collocation, setCollocation] = useState(512);
  const [epochs, setEpochs] = useState(40);
  const [meshFile, setMeshFile] = useState(null);
  const [statusMsg, setStatusMsg] = useState("");
  const [running, setRunning] = useState(false);

  useEffect(() => {
    api
      .materials()
      .then((d) => setMaterials(d.materials || {}))
      .catch(() => {
        setMaterials({
          inconel_718: { name: "Inconel 718 (Nickel-Based Superalloy)" },
          cmsx_4: { name: "CMSX-4 Single-Crystal Superalloy" },
          ti_6al_4v: { name: "Ti-6Al-4V (Titanium Alloy)" },
          ss_316l: { name: "Stainless Steel 316L" },
          al_6061: { name: "Aluminium 6061-T6" },
        });
      });
  }, []);

  async function handleLaunch(e) {
    e.preventDefault();
    if (tGasK <= 250 || tInitK < 200 || durationS <= 0) {
      setStatusMsg("Validation error: check physical temperature (K) and duration (s) bounds.");
      return;
    }
    setRunning(true);
    setStatusMsg("Preparing geometry...");
    try {
      const geo = meshFile
        ? await api.uploadGeometry(meshFile)
        : await api.createSyntheticGeometry({ name: "ui_synthetic_blade" });

      setStatusMsg("Creating simulation...");
      const sim = await api.createSimulation({
        geometry_id: geo.geometry_id,
        material_id: materialId,
        t_init_k: Number(tInitK),
        t_gas_k: Number(tGasK),
        t_coolant_k: Number(tCoolantK),
        t_root_k: Number(tRootK),
        duration_s: Number(durationS),
        arch,
        epochs: Number(epochs),
        n_collocation: Number(collocation),
      });

      setStatusMsg("Queued on GPU worker...");
      const job = await api.startTraining(sim.simulation_id);

      const poll = setInterval(async () => {
        try {
          const st = await api.trainingStatus(job.job_id);
          setStatusMsg(`Job ${st.status} (${Math.round((st.progress || 0) * 100)}%)`);
          if (st.status === "completed") {
            clearInterval(poll);
            setRunning(false);
            if (onSimulationComplete) onSimulationComplete(sim.simulation_id, st);
          } else if (st.status === "failed" || st.status === "cancelled") {
            clearInterval(poll);
            setRunning(false);
            setStatusMsg(`Job ${st.status}: ${st.error || ""}`);
          }
        } catch (err) {
          clearInterval(poll);
          setRunning(false);
          setStatusMsg(`Polling error: ${err.message}`);
        }
      }, 600);
    } catch (err) {
      setRunning(false);
      setStatusMsg(`Backend unavailable or error: ${err.message}`);
    }
  }

  return (
    <section className="panel-card">
      <div className="panel-header">
        <Cpu size={18} />
        <h3>Simulation Configuration Workspace</h3>
      </div>
      <form className="config-grid" onSubmit={handleLaunch}>
        <label>
          Material
          <select value={materialId} onChange={(e) => setMaterialId(e.target.value)}>
            {Object.entries(materials).map(([id, m]) => (
              <option key={id} value={id}>
                {m.name}
              </option>
            ))}
          </select>
        </label>

        <label>
          PINN Architecture
          <select value={arch} onChange={(e) => setArch(e.target.value)}>
            <option value="resnet">Residual PINN (ResNet)</option>
            <option value="fourier_resnet">Fourier-Feature ResNet</option>
            <option value="mlp">Baseline MLP</option>
          </select>
        </label>

        <label>
          Initial Temp (K)
          <input type="number" value={tInitK} min={200} max={2000} onChange={(e) => setTInitK(e.target.value)} />
        </label>

        <label>
          Hot Gas Temp (K)
          <input type="number" value={tGasK} min={250} max={2200} onChange={(e) => setTGasK(e.target.value)} />
        </label>

        <label>
          Coolant Temp (K)
          <input type="number" value={tCoolantK} min={200} max={1200} onChange={(e) => setTCoolantK(e.target.value)} />
        </label>

        <label>
          Blade Root Temp (K)
          <input type="number" value={tRootK} min={200} max={1500} onChange={(e) => setTRootK(e.target.value)} />
        </label>

        <label>
          Duration (s)
          <input type="number" step="0.5" value={durationS} min={0.5} max={3600} onChange={(e) => setDurationS(e.target.value)} />
        </label>

        <label>
          Collocation Points
          <input type="number" value={collocation} min={64} max={100000} onChange={(e) => setCollocation(e.target.value)} />
        </label>

        <label>
          Training Epochs
          <input type="number" value={epochs} min={5} max={20000} onChange={(e) => setEpochs(e.target.value)} />
        </label>

        <label>
          CAD Mesh (.stl/.obj/.vtk, optional)
          <div className="file-input-wrap">
            <Upload size={14} />
            <input type="file" accept=".stl,.obj,.vtk,.ply" onChange={(e) => setMeshFile(e.target.files?.[0] || null)} />
          </div>
        </label>

        <div className="config-actions">
          <button type="submit" className="btn-primary" disabled={running}>
            <Play size={15} />
            {running ? "Running..." : "Run PINN Simulation"}
          </button>
          {statusMsg && <span className="status-note">{statusMsg}</span>}
        </div>
      </form>
    </section>
  );
}
