import torch
import torchvision.transforms as transforms
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from pytorch_mnist import ConvNet

def visualize_features(image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConvNet().to(device)

    img = Image.open(image_path).convert('L')
    img = ImageOps.invert(img)
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        feature_maps = model.conv1(img_tensor)
        feature_maps = torch.relu(feature_maps)

    feature_maps = feature_maps.squeeze().cpu().numpy()
    fig, axes = plt.subplots(4, 8, figsize=(15, 8))
    fig.suptitle("Feature Maps from Conv1 (What the model 'sees')")

    for i, ax in enumerate(axes.flat):
        ax.imshow(feature_maps[i], cmap='magma')
        ax.axis('off')
    
    plt.show()

visualize_features("my_digit.jpg")