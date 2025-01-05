import torch


def select_device() -> torch.device:
    """
    Selects the best possible device for torch operations.

    :return: The preferred device depending on the hardware.

    :author: Niklas Rousset
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
