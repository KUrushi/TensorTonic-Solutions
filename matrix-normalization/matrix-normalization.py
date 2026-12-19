import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    # Write code here
    match norm_type:
        case "l1":
            ord = 1
        case "l2":
            
            ord = "fro"  if axis is None else 2
        case "max":
            ord = np.inf
        case _:
            raise ValueError(f"未実装のnorm_typeです: {norm_type=}")
    matrix = np.asarray(matrix)
    norm = np.linalg.norm(matrix, axis=axis, ord=ord, keepdims=True)
    return np.divide(matrix, np.where(norm==0, 1, norm))
            