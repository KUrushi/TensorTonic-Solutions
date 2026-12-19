import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    # Write code here
    arr = np.asarray(matrix, dtype=np.float64)

    
    match norm_type:
        case "l1":
            norm = np.abs(arr).sum(axis=axis, keepdims=True)
        case "l2":
            norm = np.sqrt(np.power(arr, 2).sum(axis=axis, keepdims=True))    
        case "max":
            norm = np.abs(arr).max(axis=axis,keepdims=True)
        case _:
            raise ValueError(f"未実装のnorm_typeです: {norm_type=}")
    out = np.zeros_like(arr)
    return np.divide(arr, norm, out=out, where=norm!=0)
            