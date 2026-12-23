import torch


def get_device():

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def hardware_information():

    device = get_device()

    info = {
        "device": str(device),
        "pytorch_version": str(torch.__version__),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda
    }

    if device.type == "cuda":

        properties = torch.cuda.get_device_properties(0)

        info.update({
            "gpu_name": properties.name,
            "total_vram_gb":
                properties.total_memory / 1024**3,
            "allocated_vram_mb":
                torch.cuda.memory_allocated() / 1024**2,
            "reserved_vram_mb":
                torch.cuda.memory_reserved() / 1024**2
        })

    return info


def synchronise(device):

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def print_hardware_information():

    for key, value in hardware_information().items():

        print(f"{key}: {value}")


if __name__ == "__main__":

    print_hardware_information()