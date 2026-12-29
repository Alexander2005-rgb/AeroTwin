
import { Canvas } from "@react-three/fiber";
import { OrbitControls, Grid } from "@react-three/drei";
import TurbineBlade from "./TurbineBlade";

export default function SimulationScene({
    wireframe = false,
    field = null,
    clipZ = 1,
}) {
    return (
        <Canvas
            camera={{
                position: [5, 3.5, 5],
                fov: 42,
            }}
            dpr={[1, 1.5]}
            gl={{
                localClippingEnabled: true,
                preserveDrawingBuffer: true,
                antialias: true,
            }}
        >
            <color attach="background" args={["#0b1120"]} />

            <ambientLight intensity={1.1} />

            <directionalLight
                position={[5, 8, 5]}
                intensity={2.5}
            />

            <directionalLight
                position={[-5, 3, -5]}
                intensity={1.5}
                color="#60a5fa"
            />

            <pointLight
                position={[0, 4, 2]}
                intensity={0.7}
                color="#38bdf8"
            />

            <TurbineBlade
                wireframe={wireframe}
                field={field}
                clipZ={clipZ}
            />

            <Grid
                position={[0, -0.51, 0]}
                args={[20, 20]}
                cellSize={0.5}
                cellColor="#263449"
                sectionSize={2}
                sectionColor="#52647c"
                fadeDistance={20}
            />

            <OrbitControls
                makeDefault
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
