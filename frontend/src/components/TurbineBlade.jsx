
import { useMemo, useEffect, useLayoutEffect } from "react";
import * as THREE from "three";
import {
    applyThermalColors,
    temperatureColor,
} from "../utils/thermal";

export default function TurbineBlade({
    wireframe = false,
    field = null,
    clipZ = 1,
}) {
    const hasBackendMesh = Boolean(
        field &&
        Array.isArray(field.vertices_m) &&
        Array.isArray(field.faces) &&
        Array.isArray(field.temperatures_k) &&
        field.vertices_m.length > 0 &&
        field.faces.length > 0
    );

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

        const blade = new THREE.ExtrudeGeometry(shape, {
            depth: 2.8,
            steps: 60,
            curveSegments: 32,
            bevelEnabled: false,
        });

        const positions = blade.attributes.position;

        for (let i = 0; i < positions.count; i++) {
            const x = positions.getX(i);
            const y = positions.getY(i);
            const z = positions.getZ(i);

            const fraction = z / 2.8;
            const angle = fraction * Math.PI / 3;
            const scale = 1 - fraction * 0.35;

            const newX = scale * (
                x * Math.cos(angle) - y * Math.sin(angle)
            );

            const newY = scale * (
                x * Math.sin(angle) + y * Math.cos(angle)
            );

            positions.setXYZ(i, newX, newY, z);
        }

        positions.needsUpdate = true;
        blade.rotateX(-Math.PI / 2);
        blade.computeVertexNormals();
        blade.computeBoundingBox();
        blade.computeBoundingSphere();

        return blade;
    }, []);

    const backendGeometry = useMemo(() => {
        if (!hasBackendMesh) return null;

        const verts = field.vertices_m;
        const faces = field.faces;
        const temps = field.temperatures_k;

        if (
            !verts.every(
                (v) => Array.isArray(v) && v.length >= 3 &&
                    v.slice(0, 3).every(Number.isFinite)
            ) ||
            !faces.every(
                (f) => Array.isArray(f) && f.length >= 3 &&
                    f.slice(0, 3).every(Number.isInteger) &&
                    f.slice(0, 3).every((index) => index >= 0 && index < verts.length)
            ) ||
            temps.length !== verts.length ||
            !temps.every(Number.isFinite)
        ) {
            throw new Error("Invalid backend mesh or temperature data.");
        }

        let minZ = Infinity;
        let maxZ = -Infinity;
        let minX = Infinity;
        let maxX = -Infinity;
        let minY = Infinity;
        let maxY = -Infinity;

        for (const [x, y, z] of verts) {
            minX = Math.min(minX, x);
            maxX = Math.max(maxX, x);
            minY = Math.min(minY, y);
            maxY = Math.max(maxY, y);
            minZ = Math.min(minZ, z);
            maxZ = Math.max(maxZ, z);
        }

        const span = Math.max(maxZ - minZ, 1e-6);
        const scale = 2.8 / span;
        const cx = (minX + maxX) / 2;
        const cy = (minY + maxY) / 2;

        const positions = new Float32Array(verts.length * 3);

        for (let i = 0; i < verts.length; i++) {
            positions[i * 3] = (verts[i][0] - cx) * scale;
            positions[i * 3 + 1] = (verts[i][2] - minZ) * scale;
            positions[i * 3 + 2] = -(verts[i][1] - cy) * scale;
        }

        const indices = new Uint32Array(faces.length * 3);

        for (let i = 0; i < faces.length; i++) {
            indices[i * 3] = faces[i][0];
            indices[i * 3 + 1] = faces[i][1];
            indices[i * 3 + 2] = faces[i][2];
        }

        let tMin = Infinity;
        let tMax = -Infinity;

        for (const temperature of temps) {
            tMin = Math.min(tMin, temperature);
            tMax = Math.max(tMax, temperature);
        }

        if (tMax <= tMin) tMax = tMin + 1;

        const colors = new Float32Array(verts.length * 3);

        for (let i = 0; i < verts.length; i++) {
            const color = temperatureColor(temps[i], tMin, tMax);
            colors[i * 3] = color.r;
            colors[i * 3 + 1] = color.g;
            colors[i * 3 + 2] = color.b;
        }

        const geometry = new THREE.BufferGeometry();

        geometry.setAttribute(
            "position",
            new THREE.BufferAttribute(positions, 3)
        );

        geometry.setAttribute(
            "color",
            new THREE.BufferAttribute(colors, 3)
        );

        geometry.setIndex(
            new THREE.BufferAttribute(indices, 1)
        );

        geometry.computeVertexNormals();
        geometry.computeBoundingBox();
        geometry.computeBoundingSphere();

        return geometry;
    }, [hasBackendMesh, field]);

    const geometry = backendGeometry || proceduralGeometry;

    const clippingPlanes = useMemo(
        () => [
            new THREE.Plane(
                new THREE.Vector3(0, -1, 0),
                2.8 * Math.max(0.1, Math.min(1, clipZ))
            ),
        ],
        [clipZ]
    );

    useLayoutEffect(() => {
        if (hasBackendMesh) return;

        if (
            field &&
            field.values &&
            field.resolution
        ) {
            applyThermalColors(proceduralGeometry, field);
        } else {
            proceduralGeometry.deleteAttribute("color");
            proceduralGeometry.deleteAttribute("temperature");
        }
    }, [hasBackendMesh, proceduralGeometry, field]);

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
            <mesh geometry={geometry}>
                {field ? (
                    <meshBasicMaterial
                        vertexColors
                        toneMapped={false}
                        wireframe={wireframe}
                        clippingPlanes={clippingPlanes}
                        clipShadows
                        side={THREE.DoubleSide}
                    />
                ) : (
                    <meshStandardMaterial
                        color="#b9c7d5"
                        metalness={0.7}
                        roughness={0.35}
                        wireframe={wireframe}
                        clippingPlanes={clippingPlanes}
                        clipShadows
                        side={THREE.DoubleSide}
                    />
                )}
            </mesh>

            <mesh position={[0, -0.12, 0]}>
                <boxGeometry args={[1.5, 0.24, 0.7]} />
                <meshStandardMaterial
                    color="#697586"
                    metalness={0.65}
                    roughness={0.4}
                    wireframe={wireframe}
                />
            </mesh>

            <mesh position={[0, -0.35, 0]}>
                <boxGeometry args={[0.9, 0.3, 0.5]} />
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
