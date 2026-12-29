import { Component, useMemo, useRef, useState } from "react";
import {
  Camera,
  Maximize2,
  RotateCcw,
  Thermometer,
  Layers3,
  Crosshair,
} from "lucide-react";
import SimulationScene from "./SimulationScene";

class SceneErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  render() {
    if (this.state.error) {
      return (
        <div className="aero-scene-error">
          <strong>3D Viewer Error</strong>
          <p>{this.state.error.message}</p>
        </div>
      );
    }

    return this.props.children;
  }
}

function getThermalStatistics(fieldData) {
  const temperatures = fieldData?.temperatures_k;

  if (Array.isArray(temperatures) && temperatures.length > 0) {
    let min = Infinity;
    let max = -Infinity;
    let maxIndex = -1;

    temperatures.forEach((value, index) => {
      if (!Number.isFinite(value)) return;

      if (value < min) min = value;

      if (value > max) {
        max = value;
        maxIndex = index;
      }
    });

    if (min !== Infinity && max !== -Infinity) {
      const vertex = fieldData.vertices_m?.[maxIndex];

      return {
        min,
        max,
        hotspot: vertex
          ? vertex.map((value) => Number(value).toFixed(4)).join(", ")
          : "Mesh vertex " + maxIndex,
        source: "Backend mesh",
      };
    }
  }

  const values = fieldData?.values;

  if (values && (Array.isArray(values) || ArrayBuffer.isView(values))) {
    let min = Infinity;
    let max = -Infinity;

    for (const value of values) {
      if (!Number.isFinite(value)) continue;
      min = Math.min(min, value);
      max = Math.max(max, value);
    }

    if (min !== Infinity) {
      return {
        min,
        max,
        hotspot: "Grid field maximum",
        source: "Grid benchmark field",
      };
    }
  }

  return {
    min: fieldData?.t_min_k ?? 520,
    max: fieldData?.t_max_k ?? 1150,
    hotspot: "Not available",
    source: "Synthetic benchmark range",
  };
}

export default function DigitalTwinViewer({
  activeSimulationId,
  fieldData,
}) {
  const [wireframe, setWireframe] = useState(false);
  const [unit, setUnit] = useState("K");
  const [clipZ, setClipZ] = useState(1);
  const [resetKey, setResetKey] = useState(0);

  const containerRef = useRef(null);

  const stats = useMemo(
    () => getThermalStatistics(fieldData),
    [fieldData]
  );

  const formatTemperature = (kelvin) => {
    if (!Number.isFinite(kelvin)) return "N/A";

    return unit === "C"
      ? `${(kelvin - 273.15).toFixed(1)} °C`
      : `${kelvin.toFixed(1)} K`;
  };

  function handleScreenshot() {
    const canvas = containerRef.current?.querySelector("canvas");

    if (!canvas) return;

    try {
      const link = document.createElement("a");
      link.download = `aerotwin_${activeSimulationId || "benchmark"}.png`;
      link.href = canvas.toDataURL("image/png");
      link.click();
    } catch (error) {
      console.error("Screenshot export failed:", error);
    }
  }

  async function handleFullscreen() {
    const element = containerRef.current;

    if (!element) return;

    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else {
        await element.requestFullscreen();
      }
    } catch (error) {
      console.error("Fullscreen operation failed:", error);
    }
  }

  const hasThermalField = Boolean(fieldData);

  return (
    <section className="panel-card aero-digital-twin">
      <div className="viewer-toolbar aero-viewer-toolbar">
        <div>
          <div className="aero-viewer-title-row">
            <h3>3D Digital Twin Thermal Viewer</h3>

            <span className="aero-viewer-badge">
              {stats.source}
            </span>
          </div>

          <span className="muted-sub">
            {activeSimulationId
              ? `Simulation: ${activeSimulationId}`
              : "Synthetic Benchmark Blade"}
            {" · "}
            Temperature range: {formatTemperature(stats.min)}
            {" – "}
            {formatTemperature(stats.max)}
          </span>
        </div>

        <div className="toolbar-controls aero-viewer-controls">
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setWireframe((value) => !value)}
          >
            <Layers3 size={14} />
            {wireframe ? "Surface" : "Wireframe"}
          </button>

          <button
            type="button"
            className="btn-secondary"
            onClick={() => setUnit((value) => value === "K" ? "C" : "K")}
          >
            Unit: {unit}
          </button>

          <label className="clip-control aero-clip-control">
            <span>Clip: {Math.round(clipZ * 100)}%</span>

            <input
              type="range"
              min="0.1"
              max="1"
              step="0.05"
              value={clipZ}
              aria-label="Blade clipping percentage"
              onChange={(event) => setClipZ(Number(event.target.value))}
            />
          </label>

          <button
            type="button"
            className="btn-secondary"
            onClick={() => setResetKey((value) => value + 1)}
            title="Reset camera"
            aria-label="Reset camera"
          >
            <RotateCcw size={14} />
          </button>

          <button
            type="button"
            className="btn-secondary"
            onClick={handleScreenshot}
            title="Export screenshot"
            aria-label="Export screenshot"
          >
            <Camera size={14} />
          </button>

          <button
            type="button"
            className="btn-secondary"
            onClick={handleFullscreen}
            title="Toggle fullscreen"
            aria-label="Toggle fullscreen"
          >
            <Maximize2 size={14} />
          </button>
        </div>
      </div>

      <div className="aero-thermal-summary">
        <div className="aero-thermal-stat">
          <Thermometer size={17} />
          <div>
            <span>Maximum temperature</span>
            <strong>{formatTemperature(stats.max)}</strong>
          </div>
        </div>

        <div className="aero-thermal-stat">
          <Thermometer size={17} />
          <div>
            <span>Minimum temperature</span>
            <strong>{formatTemperature(stats.min)}</strong>
          </div>
        </div>

        <div className="aero-thermal-stat">
          <Crosshair size={17} />
          <div>
            <span>Hotspot position</span>
            <strong>{stats.hotspot}</strong>
          </div>
        </div>
      </div>

      <div ref={containerRef} className="canvas-wrapper aero-canvas-wrapper">
        <SceneErrorBoundary>
          <SimulationScene
            key={resetKey}
            wireframe={wireframe}
            field={fieldData}
            clipZ={clipZ}
          />
        </SceneErrorBoundary>
      </div>

      <div className="aero-temperature-legend">
        <div className="aero-legend-heading">
          <span>Surface temperature distribution</span>
          <span>{unit === "K" ? "Kelvin (K)" : "Celsius (°C)"}</span>
        </div>

        <div className="aero-temperature-gradient" />

        <div className="aero-legend-values">
          <span>{formatTemperature(stats.min)}</span>
          <span>{formatTemperature((stats.min + stats.max) / 2)}</span>
          <span>{formatTemperature(stats.max)}</span>
        </div>

        <p>
          {hasThermalField
            ? "Temperature colours are derived from the supplied field data."
            : "No simulation field loaded. The viewer is displaying the base blade geometry."}
        </p>
      </div>
    </section>
  );
}
