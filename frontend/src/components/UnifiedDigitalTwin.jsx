
import { useState } from "react";
import {
    Box,
    Activity,
    PlayCircle,
    Layers3,
    Thermometer,
} from "lucide-react";

import DigitalTwinViewer from "./DigitalTwinViewer";
import ThermalAnalytics from "./ThermalAnalytics";
import TimeSeriesPlayer from "./TimeSeriesPlayer";

const MODULES = [
    {
        id: "viewer",
        label: "3D Digital Twin",
        icon: Box,
        description: "Interactive turbine geometry and thermal field",
    },
    {
        id: "thermal",
        label: "Thermal Analytics",
        icon: Activity,
        description: "Temperature distribution and hotspot analysis",
    },
    {
        id: "playback",
        label: "Time-Series Playback",
        icon: PlayCircle,
        description: "Transient temperature evolution over time",
    },
];

export default function UnifiedDigitalTwin({
    activeSimulationId,
    fieldData,
}) {
    const [activeModule, setActiveModule] = useState("viewer");

    return (
        <div className="unified-twin-page">
            <section className="unified-twin-intro">
                <div>
                    <span className="aero-eyebrow">
                        <Layers3 size={14} /> INTEGRATED DIGITAL TWIN
                    </span>

                    <h2>Thermal Intelligence Workspace</h2>

                    <p>
                        Explore the 3D turbine model, analyse thermal behaviour,
                        and inspect transient simulation results in one workspace.
                    </p>
                </div>

                <div className="unified-twin-status">
                    <span className="aero-live-indicator" />
                    DIGITAL TWIN WORKSPACE
                </div>
            </section>

            <section className="unified-twin-modules">
                {MODULES.map((module) => {
                    const Icon = module.icon;
                    const selected = activeModule === module.id;

                    return (
                        <button
                            type="button"
                            key={module.id}
                            className={`unified-module-card ${selected ? "active" : ""
                                }`}
                            onClick={() => setActiveModule(module.id)}
                        >
                            <span className="unified-module-icon">
                                <Icon size={19} />
                            </span>

                            <span className="unified-module-copy">
                                <strong>{module.label}</strong>
                                <small>{module.description}</small>
                            </span>

                            <span className="unified-module-indicator">
                                {selected ? "ACTIVE" : "OPEN"}
                            </span>
                        </button>
                    );
                })}
            </section>

            <section className="unified-twin-content">
                {activeModule === "viewer" && (
                    <DigitalTwinViewer
                        activeSimulationId={activeSimulationId}
                        fieldData={fieldData}
                    />
                )}

                {activeModule === "thermal" && <ThermalAnalytics />}

                {activeModule === "playback" && <TimeSeriesPlayer />}
            </section>

            <footer className="unified-twin-footer">
                <Thermometer size={15} />
                <span>
                    Displayed results depend on the selected dataset.
                    Verify physical units and simulation assumptions before
                    interpreting them as real turbine measurements.
                </span>
            </footer>
        </div>
    );
}
