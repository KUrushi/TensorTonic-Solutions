import torch

def ddpm_sample(
    x_T: torch.Tensor,
    betas: torch.Tensor,
    epsilon_preds: torch.Tensor,
    z_values: torch.Tensor,
) -> torch.Tensor:
    """
    Returns the final denoised sample x_0 with the shape and dtype of x_T.
    """
    betas = betas.to(dtype=x_T.dtype)
    alphas = 1.0 - betas
    alphas_hat = torch.cumprod(alphas, dim=0)

    betas = torch.flip(betas, dims=[0])
    alphas = torch.flip(alphas, dims=[0])
    alphas_hat = torch.flip(alphas_hat, dims=[0])

    x = x_T
    num_steps = betas.shape[0]
    for i in range(num_steps):
        mu = (1.0 / torch.sqrt(alphas[i])) * (
            x - (betas[i] / torch.sqrt(1.0 - alphas_hat[i])) * epsilon_preds[i]
        )
        if i == num_steps - 1:
            x = mu
        else:
            x = mu + torch.sqrt(betas[i]) * z_values[i]
    return x