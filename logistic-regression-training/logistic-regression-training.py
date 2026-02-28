import numpy as np

def _sigmoid(z):
    """Numerically stable sigmoid implementation."""
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def model(w, X, b):
    return X@w + b

def gradL(w, X, y, p):
    return (-1 / len(y) *  X.T @ (y - p), 1 / len(y) * np.sum(p - y))

def train_logistic_regression(X, y, lr=0.1, steps=1000):
    """
    Train logistic regression via gradient descent.
    Return (w, b).
    """
    w = np.float64(np.ones(X.shape[1]))
    b = float(0.)
    X = np.float64(X)
    y = np.float64(y)

    for i in range(steps):
        z = model(w, X , b)
        p = _sigmoid(z)
        
        nablaw, nablab =  gradL(w, X, y,  p)
        
        w = w - lr * nablaw
        b = b - lr * nablab
        
    return w, b