import numpy as np
from . import NeuralNetwork
from .helper import mse, linear

class LinearRegression(NeuralNetwork):
    #y = mx + b
    #L(y, y_actual) = (y - y_actual)^2
    # 
    def __init__(self, features) -> None:
        super().__init__([features, 1], linear, mse)
        self._x_mean = np.zeros(features)
        self._x_scale = np.ones(features)
        self._y_mean = np.zeros(1)
        self._y_scale = np.ones(1)
        self._has_training_data = False

    def _format_X(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim == 1:
            return X.reshape(-1, 1)
        return X

    def fit(self, xs: list[np.ndarray], a_actual: list[np.ndarray], epochs: int = 10):
        X = self._format_X(np.asarray(xs, dtype=float))
        y = np.asarray(a_actual, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)

        if not self._has_training_data:
            self._x_mean = np.mean(X, axis=0)
            self._x_scale = np.std(X, axis=0)
            self._x_scale[self._x_scale == 0] = 1.0
            self._y_mean = np.mean(y, axis=0)
            self._y_scale = np.std(y, axis=0)
            self._y_scale[self._y_scale == 0] = 1.0
            self._has_training_data = True

        super().train(list(X), list(y), epochs)

    def gradient_descent(self, x: np.ndarray, a_actual: np.ndarray, rate: float = 0.01):
        x = np.asarray(x, dtype=float).reshape(1, -1)
        a_actual = np.asarray(a_actual, dtype=float).reshape(1, -1)
        x = (x - self._x_mean) / self._x_scale
        a_actual = (a_actual - self._y_mean) / self._y_scale
        super().gradient_descent(x, a_actual, rate)

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != self.weights[0].shape[0]:
            raise ValueError(f"Expected prediction inputs with {self.weights[0].shape[0]} features")

        x = (x - self._x_mean) / self._x_scale
        return super().predict(x) * self._y_scale + self._y_mean

    def _raw_parameters(self) -> tuple[np.ndarray, float]:
        weights = self.weights[0][:, 0] * self._y_scale[0] / self._x_scale
        bias = self._y_mean[0] + self._y_scale[0] * self.biases[0][0, 0] - np.dot(self._x_mean, weights)
        return weights, float(bias)

    @property
    def m(self):
        weights = self.weights[0][:, 0] * self._y_scale[0] / self._x_scale
        return [float(weight) for weight in weights]

    @property
    def b(self):
        weights = self.weights[0][:, 0] * self._y_scale[0] / self._x_scale
        return self._y_mean[0] + self._y_scale[0] * self.biases[0][0, 0] - np.dot(self._x_mean, weights)