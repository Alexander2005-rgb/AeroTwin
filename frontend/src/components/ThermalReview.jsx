import { useEffect, useState } from "react";

import SimulationScene from "./SimulationScene";

import {
    temperatureColor
} from "../utils/thermal";


export default function ThermalReview() {

    const [field, setField] = useState(null);

    const [error, setError] = useState("");

    const [wireframe, setWireframe] = useState(false);

    const [thermal, setThermal] = useState(true);


    useEffect(() => {

        const controller = new AbortController();

        async function loadField() {

            try {

                const response = await fetch(
                    `${import.meta.env.BASE_URL}data/thermal_field.json`,
                    {
                        signal: controller.signal,
                        cache: "no-store"
                    }
                );

                if (!response.ok) {
                    throw new Error("Temperature field not found");
                }

                const data = await response.json();

                if (
                    !Number.isInteger(data.resolution) ||
                    data.resolution < 2 ||
                    data.values.length !== data.resolution ** 3 ||
                    !data.values.every(Number.isFinite) ||
                    !(data.scaleMax > data.scaleMin)
                ) {
                    throw new Error("Invalid temperature field");
                }

                setField(data);

            } catch (err) {

                if (err.name !== "AbortError") {
                    setError(err.message);
                }

            }

        }

        loadField();

        return () => controller.abort();

    }, []);


    if (error) {
        return <p>Thermal data error: {error}</p>;
    }

    if (!field) {
        return <p>Loading PINN temperature field...</p>;
    }


    const gradient = Array.from(
        { length: 101 },
        (_, i) => {

            const value =
                field.scaleMin +
                (field.scaleMax - field.scaleMin) * i / 100;

            return (
                "#" +
                temperatureColor(
                    value,
                    field.scaleMin,
                    field.scaleMax
                ).getHexString() +
                ` ${i}%`
            );

        }
    ).join(", ");


    return (
        <section className="viewer">

            <div className="viewer-header">

                <h3>PINN Thermal Analysis</h3>

                <div style={{
                    display: "flex",
                    gap: "8px"
                }}>

                    <button onClick={() => setThermal(!thermal)}>
                        {thermal ? "Solid View" : "Thermal View"}
                    </button>

                    <button
                        onClick={() => setWireframe(!wireframe)}
                    >
                        {wireframe ? "Surface" : "Wireframe"}
                    </button>

                </div>

            </div>

            <div className="metrics" style={{ padding: 16 }}>

                <div className="metric">
                    <p>Field Maximum</p>
                    <h2>{field.predictedMax.toFixed(4)}</h2>
                </div>

                <div className="metric">
                    <p>Field Minimum</p>
                    <h2>{field.predictedMin.toFixed(4)}</h2>
                </div>

                <div className="metric">
                    <p>Normalised Time</p>
                    <h2>{field.time.toFixed(2)}</h2>
                </div>

                <div className="metric">
                    <p>Grid Points</p>
                    <h2>{field.values.length.toLocaleString()}</h2>
                </div>

            </div>

            <div className="canvas">

                <SimulationScene
                    wireframe={wireframe}
                    field={thermal ? field : null}
                />

            </div>

            {thermal && (

                <div style={{ padding: 24 }}>

                    <p>Normalised Temperature</p>

                    <div style={{
                        height: 22,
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
                                    field.scaleMin +
                                    (field.scaleMax - field.scaleMin) * v
                                ).toFixed(2)}

                            </span>

                        ))}

                    </div>

                </div>

            )}

            <footer>

                PINN benchmark field mapped to blade geometry.
                Values are dimensionless, not Celsius.

            </footer>

        </section>
    );
}