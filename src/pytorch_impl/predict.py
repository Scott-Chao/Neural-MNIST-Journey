import torch
import torch.nn as nn
from PIL import Image, ImageOps
import torchvision.transforms as transforms
from src.model import ConvNet

def predict(image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ConvNet()
    model.load_state_dict(torch.load("models/mnist_cnn.pth", map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    img = Image.open(image_path).convert('L')
    img = ImageOps.invert(img)
    
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)
        prob = torch.softmax(output, dim=1) 
        prediction = torch.argmax(output, dim=1)
    
    print(f"预测结果: {prediction.item()}")
    print(f"置信度: {prob[0][prediction.item()]:.2%}")

if __name__ == "__main__":
    predict("my_digit.jpg")