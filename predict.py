import torch
import torch.nn as nn
from PIL import Image, ImageOps
import torchvision.transforms as transforms

class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = torch.relu(torch.max_pool2d(self.conv1(x), 2))
        x = torch.relu(torch.max_pool2d(self.conv2(x), 2))
        x = x.view(-1, 320)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

def predict(image_path):
    model = ConvNet()
    model.load_state_dict(torch.load("mnist_cnn.pth"))
    model.eval()

    img = Image.open(image_path).convert('L')
    img = ImageOps.invert(img)
    
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    img_tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(img_tensor)
        prob = torch.softmax(output, dim=1) 
        prediction = torch.argmax(output, dim=1)
    
    print(f"预测结果: {prediction.item()}")
    print(f"置信度: {prob[0][prediction.item()]:.2%}")

if __name__ == "__main__":
    predict("my_digit.jpg")