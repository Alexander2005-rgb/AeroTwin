import * as THREE from "three";

const clamp = (v, min, max) =>
    Math.max(min, Math.min(max, v));

const lerp = (a, b, t) =>
    a + (b - a) * t;


export function sampleTemperature(field, x, y, z) {

    const n = field.resolution;

    const gx = clamp(x, 0, 1) * (n - 1);
    const gy = clamp(y, 0, 1) * (n - 1);
    const gz = clamp(z, 0, 1) * (n - 1);

    const x0 = Math.floor(gx);
    const y0 = Math.floor(gy);
    const z0 = Math.floor(gz);

    const x1 = Math.min(x0 + 1, n - 1);
    const y1 = Math.min(y0 + 1, n - 1);
    const z1 = Math.min(z0 + 1, n - 1);

    const dx = gx - x0;
    const dy = gy - y0;
    const dz = gz - z0;

    const get = (i, j, k) =>
        field.values[(i * n + j) * n + k];

    const c00 = lerp(
        get(x0, y0, z0),
        get(x1, y0, z0),
        dx
    );

    const c01 = lerp(
        get(x0, y0, z1),
        get(x1, y0, z1),
        dx
    );

    const c10 = lerp(
        get(x0, y1, z0),
        get(x1, y1, z0),
        dx
    );

    const c11 = lerp(
        get(x0, y1, z1),
        get(x1, y1, z1),
        dx
    );

    const c0 = lerp(c00, c10, dy);
    const c1 = lerp(c01, c11, dy);

    return lerp(c0, c1, dz);
}


const STOPS = [
    [0, 0, 1],
    [0, 1, 1],
    [0, 1, 0],
    [1, 1, 0],
    [1, 0, 0]
];


export function temperatureColor(
    temperature,
    min = 0,
    max = 1
) {

    if (max <= min) {
        throw new Error("Invalid temperature scale");
    }

    const value = clamp(
        (temperature - min) / (max - min),
        0,
        1
    );

    const scaled = value * (STOPS.length - 1);

    const index = Math.min(
        Math.floor(scaled),
        STOPS.length - 2
    );

    const fraction = scaled - index;

    const a = STOPS[index];
    const b = STOPS[index + 1];

    return new THREE.Color().setRGB(
        lerp(a[0], b[0], fraction),
        lerp(a[1], b[1], fraction),
        lerp(a[2], b[2], fraction),
        THREE.SRGBColorSpace
    );
}


export function applyThermalColors(
    geometry,
    field
) {

    geometry.computeBoundingBox();

    const bounds = geometry.boundingBox;

    const size = bounds.getSize(
        new THREE.Vector3()
    );

    const positions = geometry.attributes.position;

    const colors = new Float32Array(
        positions.count * 3
    );

    const temperatures = new Float32Array(
        positions.count
    );

    for (let i = 0; i < positions.count; i++) {

        const x = (
            positions.getX(i) - bounds.min.x
        ) / (size.x || 1);

        const y = (
            positions.getY(i) - bounds.min.y
        ) / (size.y || 1);

        const z = (
            positions.getZ(i) - bounds.min.z
        ) / (size.z || 1);

        // Map the display mesh into the interior
        // of the benchmark cube.
        const temperature = sampleTemperature(
            field,
            0.1 + 0.8 * x,
            0.1 + 0.8 * y,
            0.1 + 0.8 * z
        );

        temperatures[i] = temperature;

        const color = temperatureColor(
            temperature,
            field.scaleMin,
            field.scaleMax
        );

        color.toArray(colors, i * 3);
    }

    geometry.setAttribute(
        "color",
        new THREE.BufferAttribute(colors, 3)
    );

    geometry.setAttribute(
        "temperature",
        new THREE.BufferAttribute(
            temperatures, 1
        )
    );
}