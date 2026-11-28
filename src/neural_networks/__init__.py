import numpy as np
from collections.abc import Callable

class NeuralNetwork:
    #constructor
    def __init__(self, layer_sizes: list[int], activation:Callable, loss:Callable) -> None:
        self.weights = []
        self.biases = []

        self.activation = activation
        self.loss = loss
        
        for i in range(len(layer_sizes) - 1):
            in_dim = layer_sizes[i]
            out_dim = layer_sizes[i + 1]
            
            self.weights.append(np.random.randn(in_dim, out_dim) * 0.1)
            self.biases.append(np.zeros((1, out_dim)))

    def forward_pass(self, a:np.ndarray, weight:np.ndarray, bias:np.int64, act:bool=True)->np.ndarray:
        # z = a*w +b
        # a = act(z)
        z = np.dot(a, weight) + bias 
        return self.activation(z) if act else z

    def predict(self, x:np.ndarray)->np.ndarray:
        for i in range(len(self.weights)-1):
            x = self.forward_pass(x, self.weights[i], self.biases[i])
        return self.forward_pass(x, self.weights[-1], self.biases[-1], False)

    def predict_cache(self, x:np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        zs = []
        As = [x]
        for i in range(len(self.weights)-1):
            z = self.forward_pass(As[-1], self.weights[i], self.biases[i], False)

            As.append(self.activation(z))
            zs.append(z)

        z_out = self.forward_pass(As[-1], self.weights[-1], self.biases[-1], False)

        zs.append(z_out)
        As.append(z_out)

        return zs, As
        
    def layer_gradient(self, z:np.ndarray, a:np.ndarray, a_last:np.ndarray, last_gradient:np.ndarray, weight:np.ndarray, is_output: bool = False):
        # z = w*a(-1) + b
        # a = act(z)

        # dL/da(-1) = (dL/da)(da/dz)(dz/da(-1)) 
        # dL/dw = (dL/da)(da/dz)(dz/dw)
        # dL/db =  (dL/da)(da/dz)(dz/db)

        # dL/da = 2(a - y)
        # da/dz = act'(z)
        # dz/dw = a
        # dz/da(-1) = w
        # dz/db = 1

    # 1. Last layer feed
        # dL/da(-1) = 2(a - y)*act'(z)*w
        # dL/dw = 2(a - y)*act'(z)*a(-1)
        # dL/db = 2(a - y)*act'(z)*1 
    
    # 2. Not last layer feed
        # dL/da(-1) = (dL/da)(da/dz)*w
        # dL/dw = (dL/da)(da/dz)*a(-1)
        # dL/db = (dL/da)(da/dz)*1 


        if is_output:
            dL_over_dz = last_gradient
        else:
            dL_over_dz = self.activation(z, prime=True) * last_gradient

        dL_over_dw = np.dot(a_last.T, dL_over_dz)
        dL_over_db = np.sum(dL_over_dz, axis=0, keepdims=True)
        dL_over_da = np.dot(dL_over_dz, weight.T)

        return dL_over_dw, dL_over_db, dL_over_da
         

    def gradient_descent(self, x:np.ndarray, a_actual:np.ndarray, rate:float=0.01):
        #w_n+1 = w_n - aΔf(w_n)
        zs, As = self.predict_cache(x)
        dL_over_da = np.asarray(self.loss(As[-1], a_actual, prime=True))

        for i in range(len(self.weights))[::-1]:
            dL_over_dw, dL_over_db, dL_over_da = self.layer_gradient(zs[i], As[i+1], As[i], dL_over_da, self.weights[i], (i==len(self.weights)-1))
            
            self.weights[i] -= rate*dL_over_dw
            self.biases[i] -= rate*dL_over_db
        
    def train(self, xs:list[np.ndarray], a_actual:list[np.ndarray], epochs:int=10):
        dataset = list(zip(xs, a_actual))
        
        for _ in range(epochs):
            np.random.shuffle(dataset)
            l = 0
            for x, a in dataset:
                self.gradient_descent(x, a)
                a_pred = self.predict(x)
                l += self.loss(a_pred, a)/len(xs)

            print(f"epoch {_}, mse: {l}")