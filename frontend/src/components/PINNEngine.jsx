
import { useMemo } from "react";
import {
    BrainCircuit,
    Cpu,
    Database,
    Activity,
    CheckCircle2,
    Clock3,
    AlertCircle,
} from "lucide-react";

const EMPTY_RECORDS = [];
function firstValue(object, keys) {
    for (const key of keys) {
        const value = object?.[key];
        if (value !== undefined && value !== null && value !== "") {
            return value;
        }
    }
    return null;
}

function displayValue(value) {
    if (value === null || value === undefined || value === "") {
        return "Not reported";
    }
    if (typeof value === "object") {
        return JSON.stringify(value);
    }
    return String(value);
}

function Status({ value }) {
    const status = String(value || "unknown").toLowerCase();

    if (["completed", "trained", "ready", "success"].includes(status)) {
        return (
            <span className="engine-status success">
                <CheckCircle2 size={13} /> {status}
            </span>
        );
    }

    if (["failed", "error"].includes(status)) {
        return (
            <span className="engine-status error">
                <AlertCircle size={13} /> {status}
            </span>
        );
    }

    if (["running", "training", "queued", "pending"].includes(status)) {
        return (
            <span className="engine-status running">
                <Clock3 size={13} /> {status}
            </span>
        );
    }

    return <span className="engine-status">{status}</span>;
}

export default function PINNEngine({
    models = EMPTY_RECORDS,
    simulations = EMPTY_RECORDS,
}) {
    const modelRecords = useMemo(
        () => Array.isArray(models) ? models : [],
        [models]
    );

    const simulationRecords = useMemo(
        () => Array.isArray(simulations) ? simulations : [],
        [simulations]
    );

    const summary = useMemo(() => {
        const completed = modelRecords.filter((model) =>
            ["completed", "trained", "ready", "success"].includes(
                String(firstValue(model, ["status", "state"]) || "").toLowerCase()
            )
        ).length;

        const running = modelRecords.filter((model) =>
            ["running", "training", "queued", "pending"].includes(
                String(firstValue(model, ["status", "state"]) || "").toLowerCase()
            )
        ).length;

        return { completed, running };
    }, [modelRecords]);

    return (
        <div className="pinn-engine-page">
            <section className="engine-intro panel-card">
                <div className="engine-intro-icon">
                    <BrainCircuit size={25} />
                </div>
                <div>
                    <span className="engine-eyebrow">SCIENTIFIC MACHINE LEARNING</span>
                    <h2>Physics-Informed Neural Network Engine</h2>
                    <p>
                        Model registry and simulation status for the AeroTwin
                        transient heat-conduction platform.
                    </p>
                </div>
            </section>

            <section className="engine-summary-grid">
                <article className="engine-summary-card">
                    <Database size={19} />
                    <span>Registered models</span>
                    <strong>{modelRecords.length}</strong>
                    <small>Records returned by the backend</small>
                </article>

                <article className="engine-summary-card">
                    <CheckCircle2 size={19} />
                    <span>Completed models</span>
                    <strong>{summary.completed}</strong>
                    <small>Based on reported model status</small>
                </article>

                <article className="engine-summary-card">
                    <Activity size={19} />
                    <span>Active model jobs</span>
                    <strong>{summary.running}</strong>
                    <small>Running, queued or pending</small>
                </article>

                <article className="engine-summary-card">
                    <Cpu size={19} />
                    <span>Simulation records</span>
                    <strong>{simulationRecords.length}</strong>
                    <small>Records returned by the backend</small>
                </article>
            </section>

            <section className="panel-card engine-architecture">
                <div className="engine-section-heading">
                    <div>
                        <h3>PINN Computational Workflow</h3>
                        <p>Conceptual architecture of the thermal prediction pipeline</p>
                    </div>
                    <span className="engine-tag">MODEL PIPELINE</span>
                </div>

                <div className="engine-flow">
                    <div className="engine-flow-node">
                        <span>01</span>
                        <strong>Input Coordinates</strong>
                        <small>x, y, z, time</small>
                    </div>
                    <div className="engine-flow-arrow">→</div>
                    <div className="engine-flow-node">
                        <span>02</span>
                        <strong>Neural Network</strong>
                        <small>Temperature prediction</small>
                    </div>
                    <div className="engine-flow-arrow">→</div>
                    <div className="engine-flow-node">
                        <span>03</span>
                        <strong>Autograd</strong>
                        <small>Spatial and time derivatives</small>
                    </div>
                    <div className="engine-flow-arrow">→</div>
                    <div className="engine-flow-node">
                        <span>04</span>
                        <strong>Physics Loss</strong>
                        <small>PDE and boundary constraints</small>
                    </div>
                </div>

                <div className="engine-loss-grid">
                    <div>
                        <strong>PDE residual loss</strong>
                        <p>Measures the governing heat-equation residual.</p>
                    </div>
                    <div>
                        <strong>Initial-condition loss</strong>
                        <p>Measures disagreement with the initial temperature field.</p>
                    </div>
                    <div>
                        <strong>Boundary-condition loss</strong>
                        <p>Measures disagreement with prescribed boundary conditions.</p>
                    </div>
                </div>

                <p className="engine-note">
                    This diagram describes the intended PINN workflow. It is not a
                    live training trace or evidence that a particular model has
                    completed each stage.
                </p>
            </section>

            <section className="panel-card">
                <div className="engine-section-heading">
                    <div>
                        <h3>Registered Model Checkpoints</h3>
                        <p>Model information supplied by the FastAPI model registry</p>
                    </div>
                    <span className="engine-tag">BACKEND DATA</span>
                </div>

                {modelRecords.length === 0 ? (
                    <div className="engine-empty">
                        <Database size={25} />
                        <strong>No model records available</strong>
                        <p>
                            The backend has not returned any registered models.
                            Train a simulation or check the model registry endpoint.
                        </p>
                    </div>
                ) : (
                    <div className="engine-model-list">
                        {modelRecords.map((model, index) => {
                            const name = firstValue(model, [
                                "name", "model_name", "id", "model_id", "checkpoint"
                            ]);
                            const architecture = firstValue(model, [
                                "architecture", "arch", "model_type", "type"
                            ]);
                            const status = firstValue(model, ["status", "state"]);
                            const checkpoint = firstValue(model, [
                                "checkpoint_path", "checkpoint", "path", "file"
                            ]);
                            const created = firstValue(model, [
                                "created_at", "trained_at", "timestamp"
                            ]);

                            return (
                                <article className="engine-model-card" key={String(name || index)}>
                                    <div className="engine-model-icon">
                                        <BrainCircuit size={20} />
                                    </div>
                                    <div className="engine-model-info">
                                        <strong>{displayValue(name || `Model ${index + 1}`)}</strong>
                                        <span>Architecture: {displayValue(architecture)}</span>
                                        <span>Checkpoint: {displayValue(checkpoint)}</span>
                                        <span>Created: {displayValue(created)}</span>
                                    </div>
                                    <Status value={status} />
                                </article>
                            );
                        })}
                    </div>
                )}
            </section>

            <section className="panel-card">
                <div className="engine-section-heading">
                    <div>
                        <h3>Simulation Registry</h3>
                        <p>Recent simulation records available to the application</p>
                    </div>
                    <span className="engine-tag">SIMULATIONS</span>
                </div>

                {simulationRecords.length === 0 ? (
                    <div className="engine-empty">
                        <Activity size={25} />
                        <strong>No simulations returned</strong>
                        <p>Launch a simulation from the Simulation Configuration page.</p>
                    </div>
                ) : (
                    <div className="engine-table-wrap">
                        <table className="engine-table">
                            <thead>
                                <tr>
                                    <th>Simulation</th>
                                    <th>Material</th>
                                    <th>Architecture</th>
                                    <th>Status</th>
                                </tr>
                            </thead>
                            <tbody>
                                {simulationRecords.map((simulation, index) => (
                                    <tr key={String(simulation.simulation_id || simulation.id || index)}>
                                        <td>
                                            {displayValue(
                                                firstValue(simulation, ["simulation_id", "id", "name"])
                                            )}
                                        </td>
                                        <td>
                                            {displayValue(
                                                firstValue(simulation, ["material_id", "material"])
                                            )}
                                        </td>
                                        <td>
                                            {displayValue(
                                                firstValue(simulation, ["arch", "architecture"])
                                            )}
                                        </td>
                                        <td>
                                            <Status value={firstValue(simulation, ["status", "state"])} />
                                        </td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                )}
            </section>
        </div>
    );
}
