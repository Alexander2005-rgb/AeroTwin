import numpy as np
import torch

from models.gpu_pinn import GPUPINN


def load_gpu_model(checkpoint_path, device):

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model = GPUPINN(
        width=checkpoint["width"],
        depth=checkpoint["depth"]
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model = model.to(device)

    model.eval()

    return model, checkpoint


@torch.inference_mode()
def batch_predict(
    model,
    coordinates,
    device,
    batch_size=65536
):

    coordinates = np.asarray(
        coordinates,
        dtype=np.float32
    )

    output = np.empty(
        (len(coordinates), 1),
        dtype=np.float32
    )

    for start in range(
        0,
        len(coordinates),
        batch_size
    ):

        end = min(
            start + batch_size,
            len(coordinates)
        )

        X = torch.from_numpy(
            coordinates[start:end]
        ).to(device)

        predictions = model(X)

        output[start:end] = (
            predictions.cpu().numpy()
        )

    return output