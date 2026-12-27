import { useState, useEffect } from "react";
import {
  Activity,
  Box,
  Cpu,
  LayoutDashboard,
  PlayCircle,
  Radio,
  ShieldCheck,
  Sliders,
} from "lucide-react";

import DigitalTwinViewer from "./components/DigitalTwinViewer";
import HardwareMonitor from "./components/HardwareMonitor";
import MaterialDiscovery from "./components/MaterialDiscovery";
import PerformanceAnalytics from "./components/PerformanceAnalytics";
import SensorMonitorPanel from "./components/SensorMonitorPanel";
import SimulationConfigPanel from "./components/SimulationConfigPanel";
import ThermalReview from "./components/ThermalReview";
import TimeSeriesPlayer from "./components/TimeSeriesPlayer";
import { api } from "./services/api";
import "./App.css";

const NAV_ITEMS = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "viewer", label: "3D Twin Viewer", icon: Box },
  { id: "playback", label: "Time-Series", icon: PlayCircle },
  { id: "config", label: "Simulation Config", icon: Sliders },
  { id: "discovery", label: "Material Discovery", icon: Cpu },
  { id: "analytics", label: "Performance", icon: Activity },
  { id: "validation", label: "Validation & Sensors", icon: ShieldCheck },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [apiOnline, setApiOnline] = useState(false);
  const [activeSimId, setActiveSimId] = useState(null);
  const [simulations, setSimulations] = useState([]);
  const [models, setModels] = useState([]);
  const [fieldData, setFieldData] = useState(null);

  useEffect(() => {
    api
      .health()
      .then(() => {
        setApiOnline(true);
        api.listSimulations().then((d) => setSimulations(d.simulations || [])).catch(() => {});
        api.getModels().then((d) => setModels(d.models || [])).catch(() => {});
      })
      .catch(() => setApiOnline(false));
  }, []);

  function handleSimulationComplete(simId) {
    setActiveSimId(simId);
    api.listSimulations().then((d) => setSimulations(d.simulations || [])).catch(() => {});
    api.getSimulationField(simId).then((f) => setFieldData(f)).catch(() => {});
    setActiveTab("viewer");
  }

  return (
    <div className="dashboard">
      <aside className="sidebar">
        <h1>AeroTwin</h1>
        <p>Industrial Thermal Digital Twin</p>

        <nav>
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                type="button"
                className={`nav-item ${activeTab === item.id ? "active" : ""}`}
                onClick={() => setActiveTab(item.id)}
              >
                <Icon size={18} />
                {item.label}
              </button>
            );
          })}
        </nav>
      </aside>

      <main className="workspace">
        <header className="header">
          <div>
            <h2>Digital Twin Workspace</h2>
            <p>3D Transient Heat Conduction PINN Platform</p>
          </div>
          <span className={`status ${apiOnline ? "online" : "offline"}`}>
            <Radio size={14} />
            {apiOnline ? "FastAPI Connected" : "Offline / Static Mode"}
          </span>
        </header>

        {activeTab === "overview" && (
          <>
            <section className="metrics">
              <div className="metric">
                <p>Simulations</p>
                <h2>{simulations.length}</h2>
              </div>
              <div className="metric">
                <p>Trained Models</p>
                <h2>{models.length}</h2>
              </div>
              <div className="metric">
                <p>Governing PDE</p>
                <h2>3D Heat</h2>
              </div>
              <div className="metric">
                <p>Compute Backend</p>
                <h2>PyTorch CUDA</h2>
              </div>
            </section>
            <HardwareMonitor />
            <DigitalTwinViewer activeSimulationId={activeSimId} fieldData={fieldData} />
          </>
        )}

        {activeTab === "viewer" && (
          <DigitalTwinViewer activeSimulationId={activeSimId} fieldData={fieldData} />
        )}

        {activeTab === "playback" && <TimeSeriesPlayer />}

        {activeTab === "config" && (
          <SimulationConfigPanel onSimulationComplete={handleSimulationComplete} />
        )}

        {activeTab === "discovery" && <MaterialDiscovery />}

        {activeTab === "analytics" && (
          <>
            <HardwareMonitor />
            <PerformanceAnalytics />
          </>
        )}

        {activeTab === "validation" && (
          <>
            <SensorMonitorPanel activeSimulationId={activeSimId} />
            <ThermalReview />
          </>
        )}
      </main>
    </div>
  );
}
