
import { Canvas } from "@react-three/fiber";

import {
    OrbitControls,
    Grid
} from "@react-three/drei";

import TurbineBlade from "./TurbineBlade";


export default function SimulationScene({

    wireframe = false,

    // NEW: Receive PINN temperature field
    field = null

}) {

    return (

        <Canvas

            camera={{
                position: [5, 3.5, 5],
                fov: 42
            }}

            dpr={[1, 2]}

        >

            {/* Scene background */}

            <color
                attach="background"
                args={["#0b1120"]}
            />


            {/* Lighting */}

            <ambientLight intensity={1.2} />

            <directionalLight
                position={[5, 8, 5]}
                intensity={3}
            />

            <directionalLight
                position={[-5, 3, -5]}
                intensity={2}
                color="#60a5fa"
            />


            {/* Turbine blade with thermal data */}

            <TurbineBlade
                wireframe={wireframe}
                field={field}
            />


            {/* Reference grid */}

            <Grid

                position={[0, -0.51, 0]}

                args={[20, 20]}

                cellSize={0.5}

                cellColor="#263449"

                sectionSize={2}

                sectionColor="#52647c"

                fadeDistance={20}

            />


            {/* Camera controls */}

            <OrbitControls

                target={[0, 1.2, 0]}

                enableRotate

                enableZoom

                enablePan

                enableDamping

                minDistance={2}

                maxDistance={15}

            />

        </Canvas>

    );
}
