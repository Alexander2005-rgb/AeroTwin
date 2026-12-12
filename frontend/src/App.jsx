import { useState } from "react";

import {
  Activity,
  Box,
  Cpu,
  Thermometer,
  Layers3
} from "lucide-react";

import SimulationScene
  from "./components/SimulationScene";

import "./App.css";

export default function App() {

  const [wireframe, setWireframe] =
    useState(false);

  return (
    <div className="dashboard">

      <aside className="sidebar">

        <h1>AeroTwin</h1>

        <p>Scientific ML Platform</p>

        <nav>
          <div className="nav-item active">
            <Box size={18} />
            Geometry Viewer
          </div>

          <div className="nav-item">
            <Cpu size={18} />
            PINN Engine
          </div>

          <div className="nav-item">
            <Thermometer size={18} />
            Thermal Analysis
          </div>

          <div className="nav-item">
            <Activity size={18} />
            Benchmarking
          </div>
        </nav>

      </aside>

      <main className="workspace">

        <header className="header">

          <div>
            <h2>Digital Twin Workspace</h2>
            <p>Turbine Blade — Geometry Preview</p>
          </div>

          <span className="status">
            Week 1 Prototype
          </span>

        </header>

        <section className="metrics">

          <div className="metric">
            <p>Spatial Dimensions</p>
            <h2>3D</h2>
          </div>

          <div className="metric">
            <p>Physics Model</p>
            <h2>Heat PDE</h2>
          </div>

          <div className="metric">
            <p>ML Framework</p>
            <h2>PyTorch</h2>
          </div>

          <div className="metric">
            <p>Model Connection</p>
            <h2>Offline</h2>
          </div>

        </section>

        <section className="viewer">

          <div className="viewer-header">

            <h3>Turbine Blade Geometry</h3>

            <button
              onClick={() =>
                setWireframe(!wireframe)
              }
            >
              <Layers3 size={16} />

              {wireframe
                ? "Solid View"
                : "Wireframe"}
            </button>

          </div>

          <div className="canvas">

            <SimulationScene
              wireframe={wireframe}
            />

          </div>

          <footer>
            Drag to rotate • Scroll to zoom •
            Right drag to pan
          </footer>

        </section>

      </main>

    </div>
  );
}