import { useEffect, useState } from "react";

import {
    ResponsiveContainer,
    LineChart,
    Line,
    BarChart,
    Bar,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    Legend
} from "recharts";


export default function PerformanceAnalytics() {

    const [gpu, setGpu] = useState(null);

    const [solver, setSolver] = useState(null);

    const [error, setError] = useState("");


    useEffect(() => {

        const controller = new AbortController();

        async function loadBenchmarks() {

            try {

                const files = [
                    "gpu_benchmark.json",
                    "solver_benchmark.json"
                ];

                const data = await Promise.all(

                    files.map(async file => {

                        const response = await fetch(
                            `${import.meta.env.BASE_URL}data/${file}`,
                            {
                                signal: controller.signal,
                                cache: "no-store"
                            }
                        );

                        if (!response.ok) {

                            throw new Error(
                                `Benchmark file missing: ${file}`
                            );

                        }

                        return response.json();

                    })

                );

                setGpu(data[0]);
                setSolver(data[1]);

            } catch (err) {

                if (err.name !== "AbortError") {
                    setError(err.message);
                }

            }

        }

        loadBenchmarks();

        return () => controller.abort();

    }, []);


    if (error) return <p>{error}</p>;

    if (!gpu || !solver) {
        return <p>Loading performance analytics...</p>;
    }


    const largest = gpu.results.at(-1);

    const solverLargest = solver.results.at(-1);


    return (

        <section className="analytics-section">

            <div className="section-heading">

                <h2>Performance Analytics</h2>

                <p>
                    Measured computational performance
                    and numerical accuracy
                </p>

            </div>


            <div className="analytics-metrics">

                <div className="metric">

                    <p>Points Processed</p>

                    <h2>
                        {largest.points.toLocaleString()}
                    </h2>

                </div>

                <div className="metric">

                    <p>GPU Speedup</p>

                    <h2>
                        {largest.speedup
                            ? `${largest.speedup.toFixed(2)}x`
                            : "CPU only"}
                    </h2>

                </div>

                <div className="metric">

                    <p>Numerical Solver Speedup</p>

                    <h2>
                        {solverLargest.speedup.toFixed(2)}x
                    </h2>

                </div>

                <div className="metric">

                    <p>PINN Temperature RMSE</p>

                    <h2>
                        {solverLargest.pinn_rmse.toExponential(3)}
                    </h2>

                </div>

            </div>


            <div className="analytics-grid">

                <div className="chart-panel">

                    <h3>CPU vs GPU Inference</h3>

                    <ResponsiveContainer
                        width="100%"
                        height={300}
                    >

                        <LineChart data={gpu.results}>

                            <CartesianGrid
                                strokeDasharray="3 3"
                                stroke="#334155"
                            />

                            <XAxis
                                dataKey="points"
                                tickFormatter={v =>
                                    v.toLocaleString()
                                }
                            />

                            <YAxis
                                label={{
                                    value: "Time (ms)",
                                    angle: -90,
                                    position: "insideLeft"
                                }}
                            />

                            <Tooltip />

                            <Legend />

                            <Line
                                dataKey="cpu_ms"
                                name="CPU"
                                stroke="#94a3b8"
                                strokeWidth={2}
                            />

                            {gpu.hardware.cuda_available && (

                                <Line
                                    dataKey="cuda_ms"
                                    name="GPU"
                                    stroke="#22c55e"
                                    strokeWidth={2}
                                />

                            )}

                        </LineChart>

                    </ResponsiveContainer>

                </div>


                <div className="chart-panel">

                    <h3>PINN vs Numerical Solver</h3>

                    <ResponsiveContainer
                        width="100%"
                        height={300}
                    >

                        <BarChart data={solver.results}>

                            <CartesianGrid
                                strokeDasharray="3 3"
                                stroke="#334155"
                            />

                            <XAxis
                                dataKey="resolution"
                                tickFormatter={v => `${v}³`}
                            />

                            <YAxis />

                            <Tooltip />

                            <Legend />

                            <Bar
                                dataKey="solver_ms"
                                name="Numerical solver (ms)"
                                fill="#64748b"
                            />

                            <Bar
                                dataKey="pinn_ms"
                                name="PINN inference (ms)"
                                fill="#38bdf8"
                            />

                        </BarChart>

                    </ResponsiveContainer>

                </div>


                <div className="chart-panel">

                    <h3>Numerical Accuracy Comparison</h3>

                    <ResponsiveContainer
                        width="100%"
                        height={300}
                    >

                        <BarChart data={solver.results}>

                            <CartesianGrid
                                strokeDasharray="3 3"
                                stroke="#334155"
                            />

                            <XAxis
                                dataKey="resolution"
                                tickFormatter={v => `${v}³`}
                            />

                            <YAxis />

                            <Tooltip />

                            <Legend />

                            <Bar
                                dataKey="solver_rmse"
                                name="Solver RMSE"
                                fill="#a78bfa"
                            />

                            <Bar
                                dataKey="pinn_rmse"
                                name="PINN RMSE"
                                fill="#f59e0b"
                            />

                        </BarChart>

                    </ResponsiveContainer>

                </div>


                <div className="chart-panel">

                    <h3>GPU Inference Throughput</h3>

                    <ResponsiveContainer
                        width="100%"
                        height={300}
                    >

                        <LineChart data={gpu.results}>

                            <CartesianGrid
                                strokeDasharray="3 3"
                                stroke="#334155"
                            />

                            <XAxis dataKey="points" />

                            <YAxis />

                            <Tooltip />

                            <Legend />

                            <Line
                                dataKey="cpu_throughput"
                                name="CPU points/sec"
                                stroke="#94a3b8"
                                strokeWidth={2}
                            />

                            {gpu.hardware.cuda_available && (

                                <Line
                                    dataKey="cuda_throughput"
                                    name="GPU points/sec"
                                    stroke="#22c55e"
                                    strokeWidth={2}
                                />

                            )}

                        </LineChart>

                    </ResponsiveContainer>

                </div>

            </div>

            <footer>
                Benchmark: 3D heat conduction.
                PINN inference excludes model training.
                Numerical solver runs on CPU.
                RMSE values are dimensionless.
            </footer>

        </section>

    );

}