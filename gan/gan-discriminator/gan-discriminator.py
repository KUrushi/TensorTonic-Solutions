import torch

def discriminator(x: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """
    Returns discriminator probabilities with shape (B, 1) and the dtype of x.
    """
    return torch.sigmoid(torch.matmul(x, W))
