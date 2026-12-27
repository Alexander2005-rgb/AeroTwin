import { Component, useState, useRef, useMemo } from "react";
import { Camera, Maximize2, RotateCcw } from "lucide-react";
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
        <div style={{ padding: 24, color: "#fca5a5" }}>
          3D Viewer error: {this.state.error.message}
        </div>
      );
    }
    return this.props.children;
  }
}

export default function DigitalTwinViewer({ activeSimulationId, fieldData }) {
  const [wireframe, setWireframe] = useState(false);
  const [unit, setUnit] = useState("K");
  const [scaleMode, setScaleMode] = useState("dynamic");
  const [clipZ, setClipZ] = useState(1.0);
  const [resetKey, setResetKey] = useState(0);
  const containerRef = useRef(null);

  const { tMin, tMax } = useMemo(() => {
    const arr = fieldData?.temperatures_k;
    if (Array.isArray(arr) && arr.length > 0) {
      let minV = Infinity;
      let maxV = -Infinity;
      for (let i = 0; i < arr.length; i++) {
        if (arr[i] < minV) minV = arr[i];
        if (arr[i] > maxV) maxV = arr[i];
      }
      return { tMin: minV, tMax: maxV };
    }
    return {
      tMin: fieldData?.t_min_k ?? 520,
      tMax: fieldData?.t_max_k ?? 1150,
    };
  }, [fieldData]);

  const fmt = (k) => (unit === "C" ? `${(k - 273.15).toFixed(1)} °C` : `${k.toFixed(1)} K`);

  function handleScreenshot() {
    const canvas = containerRef.current?.querySelector("canvas");
    if (!canvas) return;
    const link = document.createElement("a");
    link.download = `aerotwin_${activeSimulationId || "blade"}.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  }

  function handleFullscreen() {
    if (containerRef.current?.requestFullscreen) {
      containerRef.current.requestFullscreen();
    }
  }

  return (
    <section className="panel-card">
      <div className="viewer-toolbar">
        <div>
          <h3>3D Digital Twin Thermal Viewer</h3>
          <span className="muted-sub">
            {activeSimulationId ? `Simulation: ${activeSimulationId}` : "Synthetic Benchmark Blade"} | Range:{" "}
            {fmt(tMin)} – {fmt(tMax)}
          </span>
        </div>
        <div className="toolbar-controls">
          <button type="button" className="btn-secondary" onClick={() => setWireframe((w) => !w)}>
            {wireframe ? "Surface" : "Wireframe"}
          </button>
          <button type="button" className="btn-secondary" onClick={() => setUnit((u) => (u === "K" ? "C" : "K"))}>
            Unit: {unit}
          </button>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setScaleMode((s) => (s === "dynamic" ? "fixed" : "dynamic"))}
          >
            Scale: {scaleMode}
          </button>
          <label className="clip-control">
            Clip Z: {Math.round(clipZ * 100)}%
            <input type="range" min="0.1" max="1" step="0.05" value={clipZ} onChange={(e) => setClipZ(Number(e.target.value))} />
          </label>
          <button type="button" className="btn-secondary" onClick={() => setResetKey((k) => k + 1)} title="Reset Camera">
            <RotateCcw size={14} />
          </button>
          <button type="button" className="btn-secondary" onClick={handleScreenshot} title="Export Screenshot">
            <Camera size={14} />
          </button>
          <button type="button" className="btn-secondary" onClick={handleFullscreen} title="Fullscreen">
            <Maximize2 size={14} />
          </button>
        </div>
      </div>

      <div ref={containerRef} className="canvas-wrapper">
        <SceneErrorBoundary>
          <SimulationScene key={resetKey} wireframe={wireframe} field={fieldData} />
        </SceneErrorBoundary>
      </div>
    </section>
  );
}
