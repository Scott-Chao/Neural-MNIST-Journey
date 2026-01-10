import numpy as np

def load_data(path):
    with np.load(path) as data:
        x_train, y_train = data['x_train'], data['y_train']
        x_test, y_test = data['x_test'], data['y_test']
    return (x_train, y_train), (x_test, y_test)

(x_train, y_train), (x_test, y_test) = load_data('mnist.npz')

print(f"训练集图像维度: {x_train.shape}")
print(f"训练集标签维度: {y_train.shape}")

# 数据预处理
x_train_flat = x_train.reshape(x_train.shape[0], -1) / 255.0
print(f"展平后的维度：{x_train_flat.shape}")

batch_x = x_train_flat[:5]

W = np.random.randn(784, 128)
b = np.zeros((1, 128))

z = np.dot(batch_x, W) + b
print(f"Batch 计算结果维度: {z.shape}")