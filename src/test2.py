import numpy as np
from neural_networks.Regression import LinearRegression
from neural_networks.helper import mse, tanh

def f(x):
    return 2*x + 1

regression = LinearRegression(1)

N = 100
x_raw = np.linspace(-100, 100, N).reshape(-1, 1)
x = x_raw
y = f(x_raw)

#x_in = (np.linspace(100, 300, N)/N).reshape(-1, 1)
regression.fit(list(x), list(y), epochs=5000)
print((regression.predict(np.array([[201]]))).round())
print(f(201))

print(f"y={regression.m}x+{regression.b}")