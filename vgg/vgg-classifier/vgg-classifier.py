import torch

def vgg_classifier(features: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                   W2: torch.Tensor, b2: torch.Tensor,
                   W3: torch.Tensor, b3: torch.Tensor) -> torch.Tensor:
    """
    Returns the raw class logits with shape (B, K) and the dtype of features.
    """
    
    v = torch.flatten(features,start_dim=1)
    print(f"{v=}\n{v.shape}")
    h1 = torch.nn.functional.relu(torch.matmul(v, W1) + b1)
    h2 = torch.nn.functional.relu(torch.matmul(h1, W2) + b2)
    logits = torch.matmul(h2, W3) + b3
    return logits
