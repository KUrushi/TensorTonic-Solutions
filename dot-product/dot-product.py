import numpy as np

def dot_product(x: list, y: list) -> float:
    """
    Returns the dot product as a float.
    """
    # Write code here
    return sum(x_*y_ for x_, y_ in zip(x, y))