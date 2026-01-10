import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(a):
    """
    a = f(z)
    f'(z) = f(z) * (1 - f(z))
    """
    return a * (1 - a)

if __name__ == "__main__":
    x = np.array([1.0, 2.0, 3.0])
    w = np.array([0.2, -0.5, 0.1])
    b = -0.1

    z = np.dot(w, x) + b
    print(f"线性输出 z: {z}")

    a = sigmoid(z)
    print(f"激活输出 a: {a}")

    grad = sigmoid_derivative(a)
    print(f"该点处的 Sigmoid 梯度：{grad}")