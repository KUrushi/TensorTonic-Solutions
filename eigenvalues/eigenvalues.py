import numpy as np

def calculate_eigenvalues(matrix: list) -> np.ndarray:
    """
    Returns a sorted NumPy array of real eigenvalues.
    """
    # Write code here
    eigen_values = np.linalg.eigvals(matrix)
    return np.sort(eigen_values)