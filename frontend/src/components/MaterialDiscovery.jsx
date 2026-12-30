
import { useEffect, useMemo, useState } from "react";
import {
    Activity,
    Atom,
    CheckCircle2,
    Database,
    Gauge,
    Microscope,
    RefreshCw,
    Target,
    Waves,
} from "lucide-react";
import {
    Bar,
    BarChart,
    CartesianGrid,
    Legend,
    ResponsiveContainer,
    Tooltip,
    XAxis,
    YAxis,
} from "recharts";

const DATA_URL = `${import.meta.env.BASE_URL}data/inverse_metrics.json`;

const formatNumber = (value, digits = 4) =>
    Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "—";

const formatScientific = (value) =>
    Number.isFinite(Number(value))
        ? Number(value).toExponential(3)
        : "—";

function MetricCard({ icon: Icon, label, value, unit, description, accent }) {
    return (
        <article className={`discovery-metric-card ${accent || ""}`}>
            <div className="discovery-metric-top">
                <span>{label}</span>
                <Icon size={19} />
            </div>
            <div className="discovery-metric-value">
                {value}
                {unit && <small>{unit}</small>}
            </div>
            <p>{description}</p>
        </article>
    );
}

function ParameterComparison({ label, actual, discovered, unit, error }) {
    const actualValue = Number(actual);
    const discoveredValue = Number(discovered);
    const valid =
        Number.isFinite(actualValue) &&
        Number.isFinite(discoveredValue) &&
        actualValue !== 0;

    const accuracy = valid
        ? Math.max(0, 100 - Math.abs((actualValue - discoveredValue) / actualValue) * 100)
        : null;

    return (
        <div className="parameter-comparison">
            <div className="parameter-heading">
                <div>
                    <h4>{label}</h4>
                    <span>{unit}</span>
                </div>
                <strong>{valid ? `${accuracy.toFixed(3)}% accuracy` : "Unavailable"}</strong>
            </div>

            <div className="parameter-values">
                <div>
                    <span>Reference</span>
                    <strong>{formatNumber(actual, 6)}</strong>
                </div>
                <div>
                    <span>Discovered</span>
                    <strong>{formatNumber(discovered, 6)}</strong>
                </div>
                <div>
                    <span>Absolute error</span>
                    <strong>{error == null ? "—" : `${formatNumber(error, 4)}%`}</strong>
                </div>
            </div>

            <div className="parameter-progress">
                <div
                    style={{
                        width: `${accuracy == null ? 0 : Math.min(100, accuracy)}%`,
                    }}
                />
            </div>
        </div>
    );
}

export default function MaterialDiscovery() {
    const [metrics, setMetrics] = useState(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState("");

    useEffect(() => {
        let cancelled = false;

        async function loadMetrics() {
            try {
                setLoading(true);
                setError("");

                const response = await fetch(DATA_URL);
                if (!response.ok) {
                    throw new Error(`Unable to load inverse metrics (${response.status})`);
                }

                const data = await response.json();

                const required = [
                    "true_conductivity",
                    "discovered_conductivity",
                    "true_alpha",
                    "discovered_alpha",
                    "physical_diffusivity",
                    "sensor_mae_kelvin",
                    "sensor_rmse_kelvin",
                    "pde_residual_rmse",
                ];

                const missing = required.filter(
                    (key) => !Number.isFinite(Number(data[key]))
                );

                if (missing.length) {
                    throw new Error(`Invalid or missing metrics: ${missing.join(", ")}`);
                }

                if (!cancelled) setMetrics(data);
            } catch (err) {
                if (!cancelled) setError(err.message || "Failed to load metrics.");
            } finally {
                if (!cancelled) setLoading(false);
            }
        }

        loadMetrics();

        return () => {
            cancelled = true;
        };
    }, []);

    const comparisonData = useMemo(() => {
        if (!metrics) return [];

        return [
            {
                parameter: "Conductivity",
                reference: 100,
                discovered:
                    (metrics.discovered_conductivity / metrics.true_conductivity) * 100,
            },
            {
                parameter: "Diffusivity coefficient",
                reference: 100,
                discovered:
                    (metrics.discovered_alpha / metrics.true_alpha) * 100,
            },
        ];
    }, [metrics]);

    if (loading) {
        return (
            <div className="discovery-state">
                <RefreshCw className="discovery-spin" size={24} />
                <p>Loading material discovery results...</p>
            </div>
        );
    }

    if (error || !metrics) {
        return (
            <div className="discovery-state discovery-error">
                <Database size={25} />
                <h3>Material metrics unavailable</h3>
                <p>{error || "No inverse metrics were returned."}</p>
                <span>Check public/data/inverse_metrics.json and refresh the page.</span>
            </div>
        );
    }

    const conductivityAccuracy =
        100 - Math.abs(metrics.conductivity_error_percent);

    return (
        <section className="material-discovery-page">
            <div className="discovery-header">
                <div>
                    <div className="discovery-eyebrow">
                        <Atom size={15} />
                        INVERSE PHYSICS ENGINE
                    </div>
                    <h2>Material Discovery</h2>
                    <p>
                        Evaluate material parameters recovered by the inverse
                        physics-informed neural network.
                    </p>
                </div>

                <div className="discovery-run-info">
                    <span><CheckCircle2 size={15} /> Experiment loaded</span>
                    <small>Random seed: {metrics.seed ?? "Not recorded"}</small>
                    <small>Noise level: {metrics.noise ?? "Not recorded"}</small>
                </div>
            </div>

            <div className="discovery-section-heading">
                <div>
                    <h3>Parameter estimation</h3>
                    <p>Reference values compared with inverse model predictions</p>
                </div>
                <span className="discovery-live-label">RECORDED RESULTS</span>
            </div>

            <div className="discovery-parameter-grid">
                <ParameterComparison
                    label="Thermal conductivity"
                    actual={metrics.true_conductivity}
                    discovered={metrics.discovered_conductivity}
                    unit="W/(m·K)"
                    error={metrics.conductivity_error_percent}
                />

                <ParameterComparison
                    label="Thermal diffusivity coefficient"
                    actual={metrics.true_alpha}
                    discovered={metrics.discovered_alpha}
                    unit="Model coefficient (α)"
                    error={
                        (Math.abs(metrics.true_alpha - metrics.discovered_alpha) /
                            Math.abs(metrics.true_alpha)) *
                        100
                    }
                />
            </div>

            <div className="discovery-section-heading">
                <div>
                    <h3>Inverse model performance</h3>
                    <p>Sensor prediction and physics consistency metrics</p>
                </div>
            </div>

            <div className="discovery-metric-grid">
                <MetricCard
                    icon={Target}
                    label="Conductivity accuracy"
                    value={`${formatNumber(conductivityAccuracy, 3)}%`}
                    description="Agreement with reference conductivity"
                    accent="metric-green"
                />
                <MetricCard
                    icon={Gauge}
                    label="Physical diffusivity"
                    value={formatScientific(metrics.physical_diffusivity)}
                    unit="m²/s"
                    description="Recovered physical diffusivity"
                    accent="metric-blue"
                />
                <MetricCard
                    icon={Activity}
                    label="Sensor MAE"
                    value={formatNumber(metrics.sensor_mae_kelvin, 4)}
                    unit="K"
                    description="Mean absolute sensor prediction error"
                />
                <MetricCard
                    icon={Waves}
                    label="Sensor RMSE"
                    value={formatNumber(metrics.sensor_rmse_kelvin, 4)}
                    unit="K"
                    description="Root mean square sensor error"
                />
                <MetricCard
                    icon={Microscope}
                    label="PDE residual RMSE"
                    value={formatScientific(metrics.pde_residual_rmse)}
                    description="Recorded physics residual error"
                    accent="metric-purple"
                />
            </div>

            <div className="discovery-analysis-grid">
                <article className="discovery-chart-panel">
                    <div className="discovery-panel-heading">
                        <div>
                            <h3>Parameter recovery comparison</h3>
                            <p>Discovered value relative to reference (100%)</p>
                        </div>
                    </div>

                    <div className="discovery-chart">
                        <ResponsiveContainer width="100%" height="100%">
                            <BarChart
                                data={comparisonData}
                                margin={{ top: 12, right: 12, left: 0, bottom: 8 }}
                            >
                                <CartesianGrid strokeDasharray="3 3" stroke="#273448" />
                                <XAxis
                                    dataKey="parameter"
                                    tick={{ fill: "#aab8ca", fontSize: 11 }}
                                    axisLine={false}
                                    tickLine={false}
                                />
                                <YAxis
                                    domain={["auto", "auto"]}
                                    tick={{ fill: "#aab8ca", fontSize: 11 }}
                                    axisLine={false}
                                    tickLine={false}
                                    unit="%"
                                />
                                <Tooltip
                                    contentStyle={{
                                        background: "#101b2b",
                                        border: "1px solid #34445b",
                                        borderRadius: 8,
                                        color: "#fff",
                                    }}
                                    formatter={(value) => [`${Number(value).toFixed(4)}%`]}
                                />
                                <Legend />
                                <Bar
                                    dataKey="reference"
                                    name="Reference"
                                    fill="#64748b"
                                    radius={[5, 5, 0, 0]}
                                />
                                <Bar
                                    dataKey="discovered"
                                    name="Discovered"
                                    fill="#38bdf8"
                                    radius={[5, 5, 0, 0]}
                                />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </article>

                <article className="discovery-insight-panel">
                    <div className="discovery-panel-heading">
                        <div>
                            <h3>Experiment summary</h3>
                            <p>Recorded inverse discovery configuration</p>
                        </div>
                    </div>

                    <div className="discovery-insight-row">
                        <span>Reference conductivity</span>
                        <strong>{formatNumber(metrics.true_conductivity, 4)} W/(m·K)</strong>
                    </div>
                    <div className="discovery-insight-row">
                        <span>Discovered conductivity</span>
                        <strong>{formatNumber(metrics.discovered_conductivity, 4)} W/(m·K)</strong>
                    </div>
                    <div className="discovery-insight-row">
                        <span>Reference α</span>
                        <strong>{formatScientific(metrics.true_alpha)}</strong>
                    </div>
                    <div className="discovery-insight-row">
                        <span>Discovered α</span>
                        <strong>{formatScientific(metrics.discovered_alpha)}</strong>
                    </div>
                    <div className="discovery-insight-row">
                        <span>Noise level</span>
                        <strong>{metrics.noise ?? "—"}</strong>
                    </div>
                    <div className="discovery-insight-row">
                        <span>Random seed</span>
                        <strong>{metrics.seed ?? "—"}</strong>
                    </div>

                    <div className="discovery-note">
                        These are recorded benchmark metrics. They do not, by themselves,
                        establish accuracy on an independent physical turbine experiment.
                    </div>
                </article>
            </div>

            <div className="discovery-footer">
                <CheckCircle2 size={16} />
                Metrics successfully loaded from inverse_metrics.json
            </div>
        </section>
    );
}
