
import {
    useMemo,
    useEffect,
    useLayoutEffect
} from "react";

import * as THREE from "three";

import {
    applyThermalColors
} from "../utils/thermal";


export default function TurbineBlade({
    wireframe = false,
    field = null
}) {

    // Generate turbine blade geometry
    const geometry = useMemo(() => {

        const shape = new THREE.Shape();

        shape.moveTo(-0.6, 0);

        shape.bezierCurveTo(
            -0.5, 0.28,
            0.25, 0.23,
            0.6, 0
        );

        shape.bezierCurveTo(
            0.1, -0.04,
            -0.4, -0.18,
            -0.6, 0
        );

        const blade = new THREE.ExtrudeGeometry(
            shape,
            {
                depth: 2.8,
                steps: 60,
                curveSegments: 32,
                bevelEnabled: false
            }
        );

        const positions = blade.attributes.position;

        // Twist and taper blade geometry
        for (let i = 0; i < positions.count; i++) {

            const x = positions.getX(i);
            const y = positions.getY(i);
            const z = positions.getZ(i);

            const fraction = z / 2.8;

            const angle = fraction * Math.PI / 3;

            const scale = 1 - fraction * 0.35;

            const newX =
                scale * (
                    x * Math.cos(angle) -
                    y * Math.sin(angle)
                );

            const newY =
                scale * (
                    x * Math.sin(angle) +
                    y * Math.cos(angle)
                );

            positions.setXYZ(
                i, newX, newY, z
            );

        }

        positions.needsUpdate = true;

        blade.rotateX(-Math.PI / 2);

        blade.computeVertexNormals();
        blade.computeBoundingBox();
        blade.computeBoundingSphere();

        return blade;

    }, []);


    // NEW: Apply thermal colours
    useLayoutEffect(() => {

        if (field) {

            applyThermalColors(
                geometry,
                field
            );

        } else {

            geometry.deleteAttribute("color");
            geometry.deleteAttribute("temperature");

        }

    }, [geometry, field]);


    // Clean up geometry
    useEffect(() => {

        return () => geometry.dispose();

    }, [geometry]);


    return (

        <group>

            {/* Turbine airfoil */}

            <mesh geometry={geometry}>

                {field ? (

                    // NEW: Thermal heatmap material
                    <meshBasicMaterial
                        key="thermal"
                        vertexColors
                        toneMapped={false}
                        wireframe={wireframe}
                    />

                ) : (

                    // Original metallic material
                    <meshStandardMaterial
                        key="solid"
                        color="#b9c7d5"
                        metalness={0.7}
                        roughness={0.35}
                        wireframe={wireframe}
                    />

                )}

            </mesh>


            {/* Blade platform */}

            <mesh position={[0, -0.12, 0]}>

                <boxGeometry
                    args={[1.5, 0.24, 0.7]}
                />

                <meshStandardMaterial
                    color="#697586"
                    metalness={0.65}
                    roughness={0.4}
                    wireframe={wireframe}
                />

            </mesh>


            {/* Mounting root */}

            <mesh position={[0, -0.35, 0]}>

                <boxGeometry
                    args={[0.9, 0.3, 0.5]}
                />

                <meshStandardMaterial
                    color="#475569"
                    metalness={0.6}
                    roughness={0.4}
                    wireframe={wireframe}
                />

            </mesh>

        </group>

    );
}
