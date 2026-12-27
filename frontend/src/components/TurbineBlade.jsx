
import {
    useMemo,
    useEffect,
    useLayoutEffect
} from "react";

import * as THREE from "three";

import {
    applyThermalColors,
    temperatureColor
} from "../utils/thermal";


export default function TurbineBlade({
    wireframe = false,
    field = null
}) {

    const hasBackendMesh = Boolean(
        field &&
        Array.isArray(field.vertices_m) &&
        Array.isArray(field.faces) &&
        Array.isArray(field.temperatures_k) &&
        field.vertices_m.length > 0 &&
        field.faces.length > 0
    );

    // Generate procedural fallback blade geometry
    const proceduralGeometry = useMemo(() => {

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

    // Build actual backend mesh geometry when simulation field is loaded
    const backendGeometry = useMemo(() => {
        if (!hasBackendMesh) return null;

        const verts = field.vertices_m;
        const faces = field.faces;
        const temps = field.temperatures_k;

        let minZ = Infinity, maxZ = -Infinity;
        let minX = Infinity, maxX = -Infinity;
        let minY = Infinity, maxY = -Infinity;
        for (let i = 0; i < verts.length; i++) {
            const [x, y, z] = verts[i];
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
            if (z < minZ) minZ = z;
            if (z > maxZ) maxZ = z;
        }
        const span = Math.max(maxZ - minZ, 1e-6);
        const scale = 2.8 / span;
        const cx = 0.5 * (minX + maxX);
        const cy = 0.5 * (minY + maxY);

        const posArr = new Float32Array(verts.length * 3);
        for (let i = 0; i < verts.length; i++) {
            // Map physical (X, Y, Z_span) -> Three.js (X, Z_span_up, -Y)
            posArr[i * 3 + 0] = (verts[i][0] - cx) * scale;
            posArr[i * 3 + 1] = (verts[i][2] - minZ) * scale;
            posArr[i * 3 + 2] = -(verts[i][1] - cy) * scale;
        }

        const idxArr = new Uint32Array(faces.length * 3);
        for (let i = 0; i < faces.length; i++) {
            idxArr[i * 3 + 0] = faces[i][0];
            idxArr[i * 3 + 1] = faces[i][1];
            idxArr[i * 3 + 2] = faces[i][2];
        }

        let tMin = Infinity, tMax = -Infinity;
        for (let i = 0; i < temps.length; i++) {
            if (temps[i] < tMin) tMin = temps[i];
            if (temps[i] > tMax) tMax = temps[i];
        }
        if (tMax <= tMin) tMax = tMin + 1.0;

        const colorArr = new Float32Array(verts.length * 3);
        for (let i = 0; i < verts.length; i++) {
            const c = temperatureColor(temps[i], tMin, tMax);
            colorArr[i * 3 + 0] = c.r;
            colorArr[i * 3 + 1] = c.g;
            colorArr[i * 3 + 2] = c.b;
        }

        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
        geo.setAttribute("color", new THREE.BufferAttribute(colorArr, 3));
        geo.setIndex(new THREE.BufferAttribute(idxArr, 1));
        geo.computeVertexNormals();
        geo.computeBoundingBox();
        geo.computeBoundingSphere();
        return geo;
    }, [hasBackendMesh, field]);

    const geometry = backendGeometry || proceduralGeometry;

    // Apply legacy grid thermal colours only for Week 1-4 grid fields
    useLayoutEffect(() => {
        if (hasBackendMesh) return;

        if (
            field &&
            field.values &&
            (Array.isArray(field.values) || ArrayBuffer.isView(field.values)) &&
            field.resolution
        ) {
            applyThermalColors(proceduralGeometry, field);
        } else {
            proceduralGeometry.deleteAttribute("color");
            proceduralGeometry.deleteAttribute("temperature");
        }
    }, [hasBackendMesh, proceduralGeometry, field]);

    // Clean up geometries
    useEffect(() => {
        return () => proceduralGeometry.dispose();
    }, [proceduralGeometry]);

    useEffect(() => {
        return () => {
            if (backendGeometry) backendGeometry.dispose();
        };
    }, [backendGeometry]);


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
