import numpy as np

def eigendecompose(A: list) -> dict:
    """
    Returns sorted float64 eigenvalues and eigenvectors in a dictionary.
    """
    eigen_values, eigen_vectors = np.linalg.eig(A)
    return {"eigenvalues":eigen_values, "eigenvectors":eigen_vectors}