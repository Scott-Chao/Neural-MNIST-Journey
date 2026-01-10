import torch
import matplotlib.pyplot as plt
from src.model import ConvNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ConvNet().to(device)
model.load_state_dict(torch.load("models/mnist_cnn.pth", map_location=device, weights_only=True))

kernels = model.conv1.weight.detach().cpu()

fig, axes = plt.subplots(4, 8, figsize=(12, 6))
fig.suptitle("First Layer Convolutional Kernels (3x3)")

for i, ax in enumerate(axes.flat):
    kernel = kernels[i][0]
    im = ax.imshow(kernel, cmap='viridis') 
    ax.axis('off')

plt.show()