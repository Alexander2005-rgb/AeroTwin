import {
    useEffect,
    useMemo,
    useState
} from "react";

import SimulationScene from "./SimulationScene";

import {
    temperatureColor
} from "../utils/thermal";


export default function TimeSeriesPlayer() {

    const [series, setSeries] = useState(null);

    const [time, setTime] = useState(0);

    const [playing, setPlaying] = useState(false);

    const [speed, setSpeed] = useState(1);

    const [wireframe, setWireframe] = useState(false);

    const [error, setError] = useState("");


    // Load exported PINN predictions
    useEffect(() => {

        const controller = new AbortController();

        fetch(
            `${import.meta.env.BASE_URL}data/thermal_series.json`,
            { signal: controller.signal }
        )
            .then(response => {

                if (!response.ok) {
                    throw new Error("Time-series data not found");
                }

                return response.json();

            })
            .then(data => {

                if (
                    !Number.isInteger(data.resolution) ||
                    data.resolution < 2 ||
                    !(data.duration > 0) ||
                    !(data.scaleMax > data.scaleMin) ||
                    !Array.isArray(data.frames) ||
                    data.frames.length < 2 ||
                    data.frames.some((frame, i) =>
                        !Number.isFinite(frame.time) ||
                        (i > 0 && frame.time <= data.frames[i - 1].time) ||
                        frame.values.length !== data.resolution ** 3 ||
                        !frame.values.every(Number.isFinite)
                    )
                ) {
                    throw new Error("Invalid simulation data");
                }

                setSeries(data);

            })
            .catch(err => {

                if (err.name !== "AbortError") {
                    setError(err.message);
                }

            });

        return () => controller.abort();

    }, []);


    // Playback animation
    useEffect(() => {

        if (!playing || !series) return;

        let animationId;
        let previousTime = performance.now();

        function animate(now) {

            const elapsed =
                (now - previousTime) / 1000;

            previousTime = now;

            setTime(current => Math.min(
                series.duration,
                current + elapsed * speed
            ));

            animationId = requestAnimationFrame(animate);

        }

        animationId = requestAnimationFrame(animate);

        return () => cancelAnimationFrame(animationId);

    }, [playing, speed, series]);


    // Stop when simulation finishes
    // useEffect(() => {

    //     if (series && time >= series.duration) {
    //         setPlaying(false);
    //     }

    // }, [time, series]);


    // Interpolate between adjacent simulation frames
    const field = useMemo(() => {

        if (!series) return null;

        const frames = series.frames;

        let upper = frames.findIndex(
            frame => frame.time >= time
        );

        if (upper < 0) {
            upper = frames.length - 1;
        }

        const lower = Math.max(0, upper - 1);

        const a = frames[lower];
        const b = frames[upper];

        const ratio = b.time === a.time
            ? 0
            : Math.max(0, Math.min(
                1,
                (time - a.time) / (b.time - a.time)
            ));

        const values = new Float32Array(
            a.values.length
        );

        let minimum = Infinity;
        let maximum = -Infinity;

        for (let i = 0; i < values.length; i++) {

            values[i] =
                a.values[i] +
                (b.values[i] - a.values[i]) * ratio;

            minimum = Math.min(minimum, values[i]);
            maximum = Math.max(maximum, values[i]);

        }

        return {
            resolution: series.resolution,
            scaleMin: series.scaleMin,
            scaleMax: series.scaleMax,
            time,
            values,
            predictedMin: minimum,
            predictedMax: maximum
        };

    }, [series, time]);


    const gradient = useMemo(() => {

        if (!series) return "";

        return Array.from(
            { length: 101 },
            (_, i) => {

                const value =
                    series.scaleMin +
                    (series.scaleMax - series.scaleMin)
                    * i / 100;

                return (
                    "#" +
                    temperatureColor(
                        value,
                        series.scaleMin,
                        series.scaleMax
                    ).getHexString() +
                    ` ${i}%`
                );

            }
        ).join(", ");

    }, [series]);


    if (error) {
        return <p>Simulation error: {error}</p>;
    }

    if (!field) {
        return <p>Loading thermal simulation...</p>;
    }


    function togglePlayback() {

        if (time >= series.duration) {
            setTime(0);
        }

        setPlaying(value => !value);

    }


    return (

        <section className="viewer">

            <div className="viewer-header">

                <h3>Dynamic Thermal Simulation</h3>

                <button
                    onClick={() => setWireframe(!wireframe)}
                >
                    {wireframe ? "Surface" : "Wireframe"}
                </button>

            </div>


            <div className="metrics">

                <div className="metric">
                    <p>Maximum Temperature</p>
                    <h2>{field.predictedMax.toFixed(2)} K</h2>
                </div>

                <div className="metric">
                    <p>Minimum Temperature</p>
                    <h2>{field.predictedMin.toFixed(2)} K</h2>
                </div>

                <div className="metric">
                    <p>Simulation Time</p>
                    <h2>{time.toFixed(2)} s</h2>
                </div>

            </div>


            <div className="canvas">

                <SimulationScene
                    wireframe={wireframe}
                    field={field}
                />

            </div>


            <div className="playback-controls"
                style={{ padding: 20 }}
            >

                <div style={{
                    display: "flex",
                    justifyContent: "space-between"
                }}>

                    <span>Simulation Timeline</span>

                    <strong>
                        {time.toFixed(2)} / {series.duration}s
                    </strong>

                </div>


                <input
                    type="range"
                    min={0}
                    max={series.duration}
                    step={0.01}
                    value={time}
                    style={{ width: "100%" }}
                    onChange={event => {

                        setPlaying(false);

                        setTime(Number(event.target.value));

                    }}
                />


                <div style={{
                    display: "flex",
                    gap: 10,
                    marginTop: 12
                }}>

                    <button onClick={togglePlayback}>
                        {playing ? "Pause" : "Play"}
                    </button>

                    <button onClick={() => {

                        setPlaying(false);
                        setTime(0);

                    }}>
                        Reset
                    </button>

                    <select
                        value={speed}
                        onChange={event =>
                            setSpeed(Number(event.target.value))
                        }
                    >

                        <option value={0.25}>0.25x</option>
                        <option value={0.5}>0.5x</option>
                        <option value={1}>1x</option>
                        <option value={2}>2x</option>
                        <option value={4}>4x</option>

                    </select>

                </div>

            </div>


            <div style={{ padding: 20 }}>

                <p>Temperature Scale (K)</p>

                <div style={{
                    height: 20,
                    borderRadius: 5,
                    background:
                        `linear-gradient(to right, ${gradient})`
                }} />

                <div style={{
                    display: "flex",
                    justifyContent: "space-between",
                    marginTop: 8
                }}>

                    {[0, 0.25, 0.5, 0.75, 1].map(v => (

                        <span key={v}>

                            {(
                                series.scaleMin +
                                v * (
                                    series.scaleMax -
                                    series.scaleMin
                                )
                            ).toFixed(0)} K

                        </span>

                    ))}

                </div>

            </div>

            <footer>
                Inverse PINN benchmark temperature field
                mapped onto turbine blade geometry.
            </footer>

        </section>

    );

}