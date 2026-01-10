import numpy as np
from numpy_impl.mnist_loader import load_data
from numpy_impl.backprop import MiniNet

(x_train, y_train), (x_test, y_test) = load_data('mnist.npz')

x_train = x_train.reshape(x_train.shape[0], -1) / 255.0
x_test = x_test.reshape(x_test.shape[0], -1) / 255.0

def to_one_hot(labels, num_classes=10):
    one_hot = np.zeros((labels.shape[0], num_classes))
    for i, val in enumerate(labels):
        one_hot[i, val] = 1.0
    return one_hot

y_train_oh = to_one_hot(y_train)

input_size = 784
hidden_size = 64
output_size = 10
net = MiniNet(input_size, hidden_size, output_size)

epochs = 5
batch_size = 64
lr = 0.1

print("开始训练...")
for epoch in range(epochs):
    permutation = np.random.permutation(x_train.shape[0])
    x_train = x_train[permutation]
    y_train_oh = y_train_oh[permutation]

    for i in range(0, x_train.shape[0], batch_size):
        x_batch = x_train[i:i+batch_size]
        y_batch = y_train_oh[i:i+batch_size]

        output = net.forward(x_batch)
        net.backward(x_batch, y_batch, output, lr)

    test_out = net.forward(x_test)
    predictions = np.argmax(test_out, axis=1)
    accuracy = np.mean(predictions == y_test)
    print(f"Epoch {epoch+1}/{epochs}, Accuracy: {accuracy:.4f}")