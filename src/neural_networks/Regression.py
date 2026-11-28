import numpy as np
from . import NeuralNetwork
from .helper import mse, linear

class LinearRegression(NeuralNetwork):
    #NN -> [m, b] -> y=mx+b -> vals
    # error -> 
    def __init__(self, features) -> None:
        super().__init__([features, 1], linear, mse)

    def fit(self):
        pass


    def _format_X(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim == 1:
            return X.reshape(-1, 1)
        return X

    @property
    def m(self):
        return [weight for row in self.weights for weight in row]

    @property
    def b(self):
        return float(self.biases[0])