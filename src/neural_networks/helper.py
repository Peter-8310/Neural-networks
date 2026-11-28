import numpy as np

def tanh(x:np.ndarray, prime:bool = False) -> np.ndarray:
    p = np.tanh(x)
    if prime:
        return 1 - np.square(p)
    return p

def linear(x:np.ndarray, prime:bool = False) -> np.ndarray:
    return x if prime else np.ones(x.shape)

def mse(z:np.ndarray, z_actual:np.ndarray, prime:bool=False) ->np.ndarray | float:
    if prime:
        return 2 * (z - z_actual) / z.shape[0]
    return np.sum(np.square(z - z_actual)) / z.shape[0]