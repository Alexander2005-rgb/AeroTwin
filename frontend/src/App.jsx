
import { useEffect, useState } from "react";
import {
  Activity,
  Box,
  Cpu,
  LayoutDashboard,
  PlayCircle,
  Radio,
  ShieldCheck,
  Sliders,
  Gauge,
  Layers3,
  RefreshCw,
  Zap,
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
import PINNEngine from "./components/PINNEngine";
import ThermalAnalytics from "./components/ThermalAnalytics";
import UnifiedDigitalTwin from "./components/UnifiedDigitalTwin";

const NAV_ITEMS = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "viewer", label: "3D Twin Viewer", icon: Box },
  { id: "playback", label: "Time-Series", icon: PlayCircle },
  { id: "config", label: "Simulation Config", icon: Sliders },
  { id: "discovery", label: "Material Discovery", icon: Cpu },
  { id: "analytics", label: "Performance", icon: Activity },
  { id: "validation", label: "Validation & Sensors", icon: ShieldCheck },
  { id: "engine", label: "PINN Engine", icon: Cpu },
  { id: "thermal", label: "Thermal Analytics", icon: Activity },
  { id: "unified", label: "Unified Digital Twin", icon: Layers3 },
];

const PAGE_INFO = {
  overview: {
    title: "Overview",
    description: "Industrial thermal simulation command centre",
  },
  viewer: {
    title: "3D Digital Twin",
    description: "Explore the turbine blade thermal field",
  },
  playback: {
    title: "Time-Series Playback",
    description: "Review transient thermal behaviour over time",
  },
  config: {
    title: "Simulation Configuration",
    description: "Configure and launch PINN simulations",
  },
  discovery: {
    title: "Material Discovery",
    description: "Explore inverse estimation of material properties",
  },
  analytics: {
    title: "Performance Analytics",
    description: "Review hardware and model benchmark results",
  },
  validation: {
    title: "Validation & Sensors",
    description: "Inspect sensor readings and physics validation",
  },
  engine: {
    title: "PINN Engine",
    description: "Neural network architecture, model registry and training workflow",
  },
  thermal: {
    title: "Thermal Analytics",
    description: "Transient temperature distribution and hotspot analysis",
  },
  unified: {
    title: "Unified Digital Twin",
    description: "Integrated 3D thermal simulation and analytics workspace",
  },

};

function MetricCard({ icon: Icon, label, value, detail }) {
  return (
    <article className="aero-metric-card">
      <div className="aero-metric-top">
        <span className="aero-metric-icon">
          <Icon size={19} />
        </span>
        <span className="aero-metric-label">{label}</span>
      </div>
      <div className="aero-metric-value">{value}</div>
      <div className="aero-metric-detail">{detail}</div>
    </article>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [apiOnline, setApiOnline] = useState(false);
  const [apiChecking, setApiChecking] = useState(true);
  const [activeSimId, setActiveSimId] = useState(null);
  const [simulations, setSimulations] = useState([]);
  const [models, setModels] = useState([]);
  const [fieldData, setFieldData] = useState(null);
  const [lastChecked, setLastChecked] = useState(null);

  useEffect(() => {
    let mounted = true;

    async function loadDashboardData() {
      setApiChecking(true);

      try {
        await api.health();

        if (!mounted) return;
        setApiOnline(true);

        const [simulationResult, modelResult] = await Promise.allSettled([
          api.listSimulations(),
          api.getModels(),
        ]);

        if (!mounted) return;

        if (simulationResult.status === "fulfilled") {
          setSimulations(simulationResult.value.simulations || []);
        }

        if (modelResult.status === "fulfilled") {
          setModels(modelResult.value.models || []);
        }
      } catch {
        if (mounted) setApiOnline(false);
      } finally {
        if (mounted) {
          setApiChecking(false);
          setLastChecked(new Date());
        }
      }
    }

    loadDashboardData();

    return () => {
      mounted = false;
    };
  }, []);

  async function handleSimulationComplete(simId) {
    setActiveSimId(simId);

    setActiveTab("viewer");

    try {
      const [simulationResult, fieldResult] = await Promise.allSettled([
        api.listSimulations(),
        api.getSimulationField(simId),
      ]);

      if (simulationResult.status === "fulfilled") {
        setSimulations(simulationResult.value.simulations || []);
      }

      if (fieldResult.status === "fulfilled") {
        setFieldData(fieldResult.value);
      }
    } catch (error) {
      console.error("Unable to refresh simulation information:", error);
    }
  }

  const pageInfo = PAGE_INFO[activeTab] || PAGE_INFO.overview;

  return (
    <div className="aero-dashboard">
      <aside className="aero-sidebar">
        <div className="aero-brand">
          <div className="aero-brand-mark">
            <Activity size={23} />
          </div>
          <div>
            <h1>AeroTwin</h1>
            <p>INDUSTRIAL DIGITAL TWIN</p>
          </div>
        </div>

        <div className="aero-nav-label">WORKSPACE</div>

        <nav className="aero-navigation" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;

            return (
              <button
                key={item.id}
                type="button"
                className={`aero-nav-item ${isActive ? "active" : ""}`}
                onClick={() => setActiveTab(item.id)}
                aria-current={isActive ? "page" : undefined}
              >
                <Icon size={18} strokeWidth={1.8} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="aero-sidebar-bottom">
          <div className="aero-sidebar-status">
            <span className={`aero-status-dot ${apiOnline ? "online" : ""}`} />
            <div>
              <strong>{apiOnline ? "Backend connected" : "Static mode"}</strong>
              <span>{apiOnline ? "FastAPI service" : "API unavailable"}</span>
            </div>
          </div>
          <div className="aero-sidebar-version">AeroTwin · Engineering Workspace</div>
        </div>
      </aside>

      <main className="aero-workspace">
        <header className="aero-topbar">
          <div className="aero-page-heading">
            <div className="aero-breadcrumb">AEROTWIN / WORKSPACE</div>
            <h2>{pageInfo.title}</h2>
            <p>{pageInfo.description}</p>
          </div>

          <div className="aero-topbar-actions">
            <div className={`aero-connection ${apiOnline ? "connected" : ""}`}>
              <Radio size={15} />
              <span>
                {apiChecking
                  ? "Checking connection"
                  : apiOnline
                    ? "FastAPI Connected"
                    : "Offline / Static Mode"}
              </span>
            </div>
            <div className="aero-topbar-divider" />
            <div className="aero-platform-label">
              <span className="aero-platform-dot" />
              <span>PINN PLATFORM</span>
            </div>
          </div>
        </header>

        <div className="aero-page-content">
          {activeTab === "unified" && (
            <UnifiedDigitalTwin
              activeSimulationId={activeSimId}
              fieldData={fieldData}
            />
          )}
          {activeTab === "engine" && (
            <PINNEngine models={models} simulations={simulations} />
          )}
          {activeTab === "thermal" && (
            <ThermalAnalytics />
          )}
          {activeTab === "overview" && (
            <>
              <section className="aero-welcome">
                <div>
                  <div className="aero-eyebrow">
                    <Zap size={14} /> ENGINEERING COMMAND CENTRE
                  </div>
                  <h2>Thermal Simulation Overview</h2>
                  <p>
                    Monitor your physics-informed neural network simulations,
                    computational hardware and digital twin environment.
                  </p>
                </div>
                <div className="aero-welcome-meta">
                  <span className="aero-live-indicator" />
                  {apiOnline ? "Backend available" : "Local workspace"}
                </div>
              </section>

              <section className="aero-metrics-grid">
                <MetricCard
                  icon={Layers3}
                  label="Total Simulations"
                  value={simulations.length}
                  detail="Registered simulation runs"
                />
                <MetricCard
                  icon={Cpu}
                  label="Trained Models"
                  value={models.length}
                  detail="Available model records"
                />
                <MetricCard
                  icon={Activity}
                  label="Governing Equation"
                  value="3D Heat"
                  detail="Transient heat conduction"
                />
                <MetricCard
                  icon={Gauge}
                  label="Compute Framework"
                  value="PyTorch"
                  detail="CUDA capability reported by benchmark"
                />
              </section>

              <section className="aero-section-heading">
                <div>
                  <h3>Computational Environment</h3>
                  <p>Hardware information from your saved benchmark report</p>
                </div>
                <span className="aero-section-tag">HARDWARE</span>
              </section>

              <HardwareMonitor />

              <section className="aero-section-heading aero-twin-heading">
                <div>
                  <h3>3D Digital Twin Environment</h3>
                  <p>
                    Interactive turbine blade geometry and thermal simulation
                    visualisation
                  </p>
                </div>
                <button
                  type="button"
                  className="aero-text-button"
                  onClick={() => setActiveTab("viewer")}
                >
                  Open full viewer <Box size={15} />
                </button>
              </section>

              <DigitalTwinViewer
                activeSimulationId={activeSimId}
                fieldData={fieldData}
              />

              <div className="aero-footer-note">
                <span>
                  <RefreshCw size={13} />
                  {lastChecked
                    ? `Connection checked at ${lastChecked.toLocaleTimeString()}`
                    : "Waiting for connection check"}
                </span>
                <span>Thermal values depend on the selected simulation dataset.</span>
              </div>
            </>
          )}

          {activeTab === "viewer" && (
            <DigitalTwinViewer
              activeSimulationId={activeSimId}
              fieldData={fieldData}
            />
          )}

          {activeTab === "playback" && <TimeSeriesPlayer />}

          {activeTab === "config" && (
            <SimulationConfigPanel
              onSimulationComplete={handleSimulationComplete}
            />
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
        </div>
      </main>
    </div>
  );
}
