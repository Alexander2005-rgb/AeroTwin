import { useEffect, useState } from "react";


export default function MaterialDiscovery() {

    const [metrics, setMetrics] = useState(null);

    const [error, setError] = useState("");


    useEffect(() => {

        const controller = new AbortController();

        fetch(
            `${import.meta.env.BASE_URL}data/inverse_metrics.json`,
            { signal: controller.signal }
        )
            .then(response => {

                if (!response.ok) {
                    throw new Error("Inverse metrics not found");
                }

                return response.json();

            })
            .then(setMetrics)
            .catch(err => {

                if (err.name !== "AbortError") {
                    setError(err.message);
                }

            });

        return () => controller.abort();

    }, []);


    if (error) return <p>{error}</p>;

    if (!metrics) {
        return <p>Loading material discovery results...</p>;
    }


    return (

        <section className="viewer">

            <div className="viewer-header">
                <h3>Inverse Material Discovery</h3>
            </div>

            <div className="metrics">

                <div className="metric">

                    <p>Reference Conductivity</p>

                    <h2>
                        {metrics.true_conductivity.toFixed(3)}
                    </h2>

                    <small>W/(m·K)</small>

                </div>


                <div className="metric">

                    <p>Discovered Conductivity</p>

                    <h2>
                        {metrics.discovered_conductivity.toFixed(3)}
                    </h2>

                    <small>W/(m·K)</small>

                </div>


                <div className="metric">

                    <p>Parameter Error</p>

                    <h2>
                        {metrics.conductivity_error_percent.toFixed(2)}%
                    </h2>

                </div>


                <div className="metric">

                    <p>Discovered Diffusivity</p>

                    <h2>
                        {metrics.physical_diffusivity.toExponential(3)}
                    </h2>

                    <small>m²/s</small>

                </div>


                <div className="metric">

                    <p>Sensor RMSE</p>

                    <h2>
                        {metrics.sensor_rmse_kelvin.toFixed(3)} K
                    </h2>

                </div>


                <div className="metric">

                    <p>Physics Residual RMSE</p>

                    <h2>
                        {metrics.pde_residual_rmse.toFixed(5)}
                    </h2>

                </div>

            </div>

        </section>

    );

}