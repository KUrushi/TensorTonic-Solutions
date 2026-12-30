import torch

def gan_losses(real_probs: torch.Tensor, fake_probs: torch.Tensor) -> dict:
    """
    Returns discriminator_loss and generator_loss, each a 0-dimensional tensor with the dtype of the inputs or a Python float.
    """
    epsilons = 10 ** -8
    real_probs = torch.clip(real_probs, epsilons, 1-epsilons)
    fake_probs = torch.clip(fake_probs, epsilons, 1-epsilons)
    LD = -torch.mean(torch.log(real_probs) + torch.log(1-fake_probs))
    LG = -torch.mean(torch.log(fake_probs))
    return {"discriminator_loss": LD, "generator_loss": LG}
