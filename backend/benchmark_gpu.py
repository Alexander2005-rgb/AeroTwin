import json
import time
from pathlib import Path

import numpy as np
import torch

from optimisation.device import (
    hardware_information,
    synchronise
)

from optimisation.batch_inference import (
    load_gpu_model,
    batch_predict
)


ROOT = Path(__file__).resolve().parent

checkpoint = ROOT / "checkpoints" / "gpu_pinn.pth"

rng = np.random.default_rng(42)

sizes = [
    1000,
    10000,
    100000,
    500000,
    1000000
]

devices = [torch.device("cpu")]

if torch.cuda.is_available():

    devices.append(
        torch.device("cuda")
    )

results = []

models = {
    str(device): load_gpu_model(
        checkpoint,
        device
    )[0]
    for device in devices
}


for size in sizes:

    X = rng.random(
        (size, 4),
        dtype=np.float32
    )

    record = {
        "points": size
    }

    for device in devices:

        name = str(device)

        model = models[name]

        # Warm-up
        batch_predict(
            model,
            X[:min(size, 10000)],
            device
        )

        synchronise(device)

        durations = []

        for _ in range(5):

            synchronise(device)

            start = time.perf_counter()

            predictions = batch_predict(
                model,
                X,
                device
            )

            synchronise(device)

            durations.append(
                time.perf_counter() - start
            )

        median = float(
            np.median(durations)
        )

        record[f"{name}_ms"] = median * 1000

        record[f"{name}_throughput"] = (
            size / median
        )

        if not np.isfinite(predictions).all():

            raise ValueError(
                "Invalid predictions"
            )

    if "cuda_ms" in record:

        record["speedup"] = (
            record["cpu_ms"]
            / record["cuda_ms"]
        )

    results.append(record)

    print(record)


output = (
    ROOT.parent
    / "frontend"
    / "public"
    / "data"
)

output.mkdir(
    parents=True,
    exist_ok=True
)

with open(output / "gpu_benchmark.json", "w") as f:

    json.dump(
        {
            "hardware": hardware_information(),
            "cpu_threads": torch.get_num_threads(),
            "repetitions": 5,
            "results": results
        },
        f,
        indent=4,
        allow_nan=False
    )

print("GPU benchmark completed.")