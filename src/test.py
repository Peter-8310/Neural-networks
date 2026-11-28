import numpy as np
from neural_networks import NeuralNetwork
from neural_networks.helper import mse, tanh

def f(x):
    return 2*x + 1

nn = NeuralNetwork([1, 3, 1], tanh, mse)

N = 100
x_raw = np.linspace(-100, 100, N).reshape(-1, 1)
x = x_raw / N
y = f(x_raw) / N

x_in = (np.linspace(100, 300, N)/N).reshape(-1, 1)
nn.train(list(x), list(y), epochs=5000)
print((nn.predict(x_in)*N).round())
print(f(x_in)*N)
