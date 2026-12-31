
import { useEffect, useMemo, useState } from "react";
import {
    Activity,
    AlertCircle,
    CheckCircle2,
    Flame,
    Gauge,
    Thermometer,
} from "lucide-react";
import {
    Bar,
    BarChart,
    CartesianGrid,
    Legend,
    Line,
    LineChart,
    ResponsiveContainer,
    Tooltip,
    XAxis,
    YAxis,
} from "recharts";

const SERIES_URL = `${import.meta.env.BASE_URL}data/thermal_series.json`;
const FIELD_URL = `${import.meta.env.BASE_URL}data/thermal_field.json`;

const format = (value, digits = 2) =>
    Number.isFinite(value) ? value.toFixed(digits) : "—";

function Metric({ icon: Icon, label, value, unit, detail }) {
    return (
        <article className="thermal-metric-card">
            <div className="thermal-metric-heading">
                <span>{label}</span>
                <Icon size={19} />
            </div>
            <div className="thermal-metric-value">
                {value}
                {unit && <small>{unit}</small>}
            </div>
            <p>{detail}</p>
        </article>
    );
}

function calculateStats(values) {
    if (!values?.length) {
        return { min: 0, max: 0, mean: 0 };
    }

    let min = Infinity;
    let max = -Infinity;
    let sum = 0;

    for (const value of values) {
        min = Math.min(min, value);
        max = Math.max(max, value);
        sum += value;
    }

    return {
        min,
        max,
        mean: sum / values.length,
    };
}

function makeHistogram(values, bins = 12) {
    if (!values.length) return [];

    const { min, max } = calculateStats(values);
    const width = max === min ? 1 : (max - min) / bins;

    const result = Array.from({ length: bins }, (_, index) => ({
        range: `${format(min + index * width, 0)}–${format(
            index === bins - 1 ? max : min + (index + 1) * width,
            0
        )}`,
        count: 0,
    }));

    for (const value of values) {
        const index = Math.min(
            bins - 1,
            Math.floor((value - min) / width)
        );
        result[index].count += 1;
    }

    return result;
}

export default function ThermalAnalytics() {
    const [series, setSeries] = useState(null);
    const [field, setField] = useState(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState("");
    const [selectedIndex, setSelectedIndex] = useState(0);
    const [threshold, setThreshold] = useState(330);

    useEffect(() => {
        const controller = new AbortController();

        async function loadData() {
            try {
                setLoading(true);
                setError("");

                const [seriesResponse, fieldResponse] = await Promise.all([
                    fetch(SERIES_URL, { signal: controller.signal }),
                    fetch(FIELD_URL, { signal: controller.signal }),
                ]);

                if (!seriesResponse.ok || !fieldResponse.ok) {
                    throw new Error("Unable to load one or more thermal datasets.");
                }

                const [seriesData, fieldData] = await Promise.all([
                    seriesResponse.json(),
                    fieldResponse.json(),
                ]);

                if (
                    !Array.isArray(seriesData.frames) ||
                    seriesData.frames.length === 0 ||
                    !Number.isFinite(seriesData.duration)
                ) {
                    throw new Error("Invalid thermal time-series structure.");
                }

                const expectedPoints = seriesData.resolution ** 3;

                for (const frame of seriesData.frames) {
                    if (
                        !Array.isArray(frame.values) ||
                        frame.values.length !== expectedPoints ||
                        !frame.values.every(Number.isFinite) ||
                        !Number.isFinite(frame.time)
                    ) {
                        throw new Error("A thermal frame contains invalid data.");
                    }
                }

                if (!controller.signal.aborted) {
                    setSeries(seriesData);
                    setField(fieldData);
                    setSelectedIndex(0);
                }
            } catch (err) {
                if (err.name !== "AbortError") {
                    setError(err.message || "Thermal data loading failed.");
                }
            } finally {
                if (!controller.signal.aborted) {
                    setLoading(false);
                }
            }
        }

        loadData();

        return () => controller.abort();
    }, []);

    const frames = useMemo(
        () => series?.frames ?? [],
        [series]
    );

    const selectedFrame = frames[selectedIndex] ?? null;

    const values = useMemo(
        () => selectedFrame?.values ?? [],
        [selectedFrame]
    );

    const stats = useMemo(
        () => calculateStats(values),
        [values]
    );

    const histogram = useMemo(
        () => makeHistogram(values),
        [values]
    );

    const hotspotCount = useMemo(
        () => values.filter((value) => value >= threshold).length,
        [values, threshold]
    );

    const transientData = useMemo(() => {
        return frames.map((frame) => {
            const frameStats = calculateStats(frame.values);

            return {
                time: frame.time,
                minimum: frameStats.min,
                maximum: frameStats.max,
                average: frameStats.mean,
            };
        });
    }, [frames]);

    const hotspotPercentage = values.length
        ? (hotspotCount / values.length) * 100
        : 0;

    if (loading) {
        return (
            <div className="thermal-state">
                <Activity size={24} />
                <p>Loading thermal simulation data...</p>
            </div>
        );
    }

    if (error || !series || !selectedFrame) {
        return (
            <div className="thermal-state thermal-error">
                <AlertCircle size={25} />
                <h3>Thermal analytics unavailable</h3>
                <p>{error || "No thermal frames were found."}</p>
            </div>
        );
    }

    return (
        <section className="thermal-analytics-page">
            <header className="thermal-header">
                <div>
                    <span className="thermal-eyebrow">
                        <Activity size={15} />
                        TRANSIENT THERMAL ANALYSIS
                    </span>
                    <h2>Thermal Analytics</h2>
                    <p>
                        Temperature distribution, hotspot analysis and
                        time-dependent thermal behaviour.
                    </p>
                </div>

                <div className="thermal-dataset-status">
                    <CheckCircle2 size={16} />
                    Thermal datasets loaded
                </div>
            </header>

            <div className="thermal-overview">
                <Metric
                    icon={Thermometer}
                    label="Minimum temperature"
                    value={format(stats.min)}
                    unit="K"
                    detail="Selected simulation frame"
                />
                <Metric
                    icon={Flame}
                    label="Maximum temperature"
                    value={format(stats.max)}
                    unit="K"
                    detail="Selected simulation frame"
                />
                <Metric
                    icon={Gauge}
                    label="Average temperature"
                    value={format(stats.mean)}
                    unit="K"
                    detail="Mean of all grid points"
                />
                <Metric
                    icon={Activity}
                    label="Temperature range"
                    value={format(stats.max - stats.min)}
                    unit="K"
                    detail="Maximum minus minimum"
                />
            </div>

            <article className="thermal-panel thermal-timeline-panel">
                <div className="thermal-panel-heading">
                    <div>
                        <h3>Simulation time explorer</h3>
                        <p>Select a frame to inspect its temperature field.</p>
                    </div>
                    <strong>
                        {format(selectedFrame.time, 2)} / {format(series.duration, 2)} s
                    </strong>
                </div>

                <input
                    className="thermal-range"
                    type="range"
                    min="0"
                    max={frames.length - 1}
                    step="1"
                    value={selectedIndex}
                    onChange={(event) => setSelectedIndex(Number(event.target.value))}
                    aria-label="Select thermal simulation frame"
                />

                <div className="thermal-timeline-labels">
                    <span>0.00 s</span>
                    <span>Frame {selectedIndex + 1} of {frames.length}</span>
                    <span>{format(series.duration, 2)} s</span>
                </div>
            </article>

            <div className="thermal-chart-grid">
                <article className="thermal-panel">
                    <div className="thermal-panel-heading">
                        <div>
                            <h3>Temperature distribution</h3>
                            <p>Histogram for the selected frame</p>
                        </div>
                        <span className="thermal-unit-tag">KELVIN</span>
                    </div>

                    <div className="thermal-chart">
                        <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={histogram}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#29394d" />
                                <XAxis
                                    dataKey="range"
                                    tick={{ fill: "#9aabc0", fontSize: 9 }}
                                    interval={1}
                                    angle={-20}
                                    textAnchor="end"
                                    height={48}
                                />
                                <YAxis
                                    tick={{ fill: "#9aabc0", fontSize: 10 }}
                                />
                                <Tooltip
                                    contentStyle={{
                                        background: "#101b2b",
                                        border: "1px solid #34445b",
                                        borderRadius: 8,
                                    }}
                                />
                                <Bar
                                    dataKey="count"
                                    name="Grid points"
                                    fill="#38bdf8"
                                    radius={[4, 4, 0, 0]}
                                />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </article>

                <article className="thermal-panel">
                    <div className="thermal-panel-heading">
                        <div>
                            <h3>Transient temperature evolution</h3>
                            <p>Temperature changes across all recorded frames</p>
                        </div>
                        <span className="thermal-unit-tag">KELVIN</span>
                    </div>

                    <div className="thermal-chart">
                        <ResponsiveContainer width="100%" height="100%">
                            <LineChart data={transientData}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#29394d" />
                                <XAxis
                                    dataKey="time"
                                    type="number"
                                    domain={[0, series.duration]}
                                    tick={{ fill: "#9aabc0", fontSize: 10 }}
                                    unit="s"
                                />
                                <YAxis
                                    tick={{ fill: "#9aabc0", fontSize: 10 }}
                                    domain={["auto", "auto"]}
                                />
                                <Tooltip
                                    contentStyle={{
                                        background: "#101b2b",
                                        border: "1px solid #34445b",
                                        borderRadius: 8,
                                    }}
                                    labelFormatter={(value) => `Time: ${value} s`}
                                />
                                <Legend />
                                <Line
                                    type="monotone"
                                    dataKey="maximum"
                                    name="Maximum"
                                    stroke="#fb7185"
                                    dot={false}
                                    strokeWidth={2}
                                />
                                <Line
                                    type="monotone"
                                    dataKey="average"
                                    name="Average"
                                    stroke="#38bdf8"
                                    dot={false}
                                    strokeWidth={2}
                                />
                                <Line
                                    type="monotone"
                                    dataKey="minimum"
                                    name="Minimum"
                                    stroke="#4ade80"
                                    dot={false}
                                    strokeWidth={2}
                                />
                            </LineChart>
                        </ResponsiveContainer>
                    </div>
                </article>
            </div>

            <article className="thermal-panel thermal-hotspot-panel">
                <div className="thermal-panel-heading">
                    <div>
                        <h3>Thermal hotspot analysis</h3>
                        <p>
                            Count grid points at or above the selected temperature threshold.
                        </p>
                    </div>
                    <Flame size={21} color="#fb923c" />
                </div>

                <div className="thermal-threshold-control">
                    <label htmlFor="hotspot-threshold">
                        Hotspot threshold
                    </label>
                    <strong>{threshold} K</strong>
                </div>

                <input
                    id="hotspot-threshold"
                    className="thermal-range"
                    type="range"
                    min="280"
                    max="800"
                    step="1"
                    value={threshold}
                    onChange={(event) => setThreshold(Number(event.target.value))}
                />

                <div className="thermal-hotspot-results">
                    <div>
                        <span>Hot grid points</span>
                        <strong>{hotspotCount.toLocaleString("en-GB")}</strong>
                    </div>
                    <div>
                        <span>Hotspot proportion</span>
                        <strong>{format(hotspotPercentage)}%</strong>
                    </div>
                    <div>
                        <span>Total grid points</span>
                        <strong>{values.length.toLocaleString("en-GB")}</strong>
                    </div>
                </div>
            </article>

            <article className="thermal-panel thermal-metadata-panel">
                <div className="thermal-panel-heading">
                    <div>
                        <h3>Dataset information</h3>
                        <p>Source and simulation metadata</p>
                    </div>
                </div>

                <div className="thermal-metadata-grid">
                    <div>
                        <span>Time-series resolution</span>
                        <strong>{series.resolution}³</strong>
                    </div>
                    <div>
                        <span>Recorded frames</span>
                        <strong>{frames.length}</strong>
                    </div>
                    <div>
                        <span>Simulation duration</span>
                        <strong>{format(series.duration)} s</strong>
                    </div>
                    <div>
                        <span>Time-series units</span>
                        <strong>{series.units}</strong>
                    </div>
                    <div>
                        <span>Time-series domain</span>
                        <strong>{series.domain}</strong>
                    </div>
                    <div>
                        <span>Conductivity</span>
                        <strong>
                            {Number.isFinite(series.conductivity)
                                ? `${format(series.conductivity, 4)} W/(m·K)`
                                : "Not provided"}
                        </strong>
                    </div>
                    <div>
                        <span>Separate field resolution</span>
                        <strong>{field?.resolution ?? "Unavailable"}³</strong>
                    </div>
                    <div>
                        <span>Separate field units</span>
                        <strong>{field?.units ?? "Unavailable"}</strong>
                    </div>
                </div>

                <p className="thermal-scientific-note">
                    The thermal field dataset is dimensionless and uses a unit-cube
                    domain. It is reported separately from the Kelvin time series.
                    Hotspot counts refer to grid points, not physical blade regions.
                </p>
            </article>
        </section>
    );
}
