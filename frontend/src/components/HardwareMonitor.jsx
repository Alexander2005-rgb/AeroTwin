import { useEffect, useState } from "react";

import {
  Cpu,
  MemoryStick,
  Monitor
} from "lucide-react";


export default function HardwareMonitor() {

  const [hardware, setHardware] = useState(null);

  const [error, setError] = useState("");


  useEffect(() => {

    const controller = new AbortController();

    fetch(
      `${import.meta.env.BASE_URL}data/gpu_benchmark.json`,
      { signal: controller.signal }
    )
      .then(response => {

        if (!response.ok) {
          throw new Error("Hardware report not found");
        }

        return response.json();

      })
      .then(data => setHardware(data.hardware))
      .catch(err => {

        if (err.name !== "AbortError") {
          setError(err.message);
        }

      });

    return () => controller.abort();

  }, []);


  if (error) return <p>{error}</p>;

  if (!hardware) {
    return <p>Loading hardware information...</p>;
  }


  return (

    <section className="hardware-panel">

      <h2>Hardware Acceleration</h2>

      <p>Hardware snapshot from the last benchmark</p>

      <div className="analytics-metrics">

        <div className="metric">

          <Cpu size={24} />

          <p>Compute Device</p>

          <h3>
            {hardware.device.toUpperCase()}
          </h3>

        </div>


        <div className="metric">

          <Monitor size={24} />

          <p>Graphics Processor</p>

          <h3>
            {hardware.gpu_name || "CPU execution"}
          </h3>

        </div>


        <div className="metric">

          <MemoryStick size={24} />

          <p>Total GPU Memory</p>

          <h3>
            {hardware.total_vram_gb
              ? `${hardware.total_vram_gb.toFixed(2)} GB`
              : "N/A"}
          </h3>

        </div>


        <div className="metric">

          <Cpu size={24} />

          <p>CUDA Runtime</p>

          <h3>
            {hardware.cuda_version || "Unavailable"}
          </h3>

        </div>

      </div>

    </section>

  );

}