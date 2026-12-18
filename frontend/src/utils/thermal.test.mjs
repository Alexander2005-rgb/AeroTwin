import assert from "node:assert/strict";

import {
    sampleTemperature,
    temperatureColor
} from "./thermal.js";


// Synthetic linear scalar field:
// T(x,y,z) = (x + 2y + 3z) / 6

const field = {
    resolution: 2,
    values: []
};

for (let x = 0; x <= 1; x++) {
    for (let y = 0; y <= 1; y++) {
        for (let z = 0; z <= 1; z++) {

            field.values.push(
                (x + 2 * y + 3 * z) / 6
            );

        }
    }
}


// Test 1: Origin
assert.equal(
    sampleTemperature(field, 0, 0, 0),
    0
);


// Test 2: Opposite corner
assert.equal(
    sampleTemperature(field, 1, 1, 1),
    1
);


// Test 3: Cube centre
assert.ok(
    Math.abs(
        sampleTemperature(field, 0.5, 0.5, 0.5)
        - 0.5
    ) < 1e-10
);


// Test 4: Arbitrary point
const expected = (
    0.2 + 2 * 0.4 + 3 * 0.8
) / 6;

assert.ok(
    Math.abs(
        sampleTemperature(field, 0.2, 0.4, 0.8)
        - expected
    ) < 1e-10
);


// Test 5: Cold colour
assert.equal(
    temperatureColor(0).getHexString(),
    "0000ff"
);


// Test 6: Middle colour
assert.equal(
    temperatureColor(0.5).getHexString(),
    "00ff00"
);


// Test 7: Hot colour
assert.equal(
    temperatureColor(1).getHexString(),
    "ff0000"
);

console.log("All 7 thermal rendering tests passed.");