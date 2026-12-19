import numpy as np

def dot_product(x: list, y: list) -> float:
    """
    Returns the dot product as a float.
    """
    # Write code here
    outputs = 0.0
    for x_, y_ in zip(x, y):
        outputs += x_ * y_
    return outputs