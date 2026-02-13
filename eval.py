import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import cv2 as cv

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)

MODEL_PATH = "./mnist_cnn_single_epoch.pt"
TEST_IMAGE_PATH = "mnist_test.jpg"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

img = cv.imread(TEST_IMAGE_PATH, cv.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError(f"Could not load image at {TEST_IMAGE_PATH}")

img = cv.resize(img, (28, 28))

# Optional: invert if background is white
# Uncomment if predictions are wrong
# img = cv.bitwise_not(img)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

img = transform(img)

img = img.unsqueeze(0).to(device)

model = Net().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

with torch.no_grad():
    output = model(img)
    pred = output.argmax(dim=1)
    print("Predicted digit:", pred.item())

