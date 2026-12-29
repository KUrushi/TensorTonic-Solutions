import torch

def dropout(x: torch.Tensor, p: float, training: bool,
            mask: torch.Tensor) -> torch.Tensor:
    """
    Returns the inverted-dropout output with the shape and dtype of x.
    """
    if training:
        if p == 1.0:
            return toch.zeros(x.shape )
        return x * mask / (1 - p)
    return x
