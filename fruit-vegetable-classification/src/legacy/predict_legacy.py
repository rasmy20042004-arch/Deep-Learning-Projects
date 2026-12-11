from pathlib import Path
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# =====================================
# Model Definition
# =====================================

class VegFruitCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# =====================================
# Paths
# =====================================

MODEL_PATH = Path(__file__).resolve().parents[2] / "runs" / "legacy_baseline" / "Image_classify.pth"

IMAGE_PATH = Path(__file__).resolve().parents[2] / "data" / "Data" / "test" / "watermelon" / "Image_5.jpg"

# =====================================
# Device
# =====================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =====================================
# Load Saved Model
# =====================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device, weights_only=False
)

class_names = checkpoint["class_names"]

model = VegFruitCNN(
    num_classes=len(class_names)
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(device)
model.eval()

print("Model loaded successfully")

# =====================================
# Load Image
# =====================================

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

image = Image.open(
    IMAGE_PATH
).convert("RGB")

input_tensor = transform(image)
input_tensor = input_tensor.unsqueeze(0)
input_tensor = input_tensor.to(device)

# =====================================
# Prediction
# =====================================

with torch.no_grad():

    output = model(input_tensor)

    probabilities = torch.softmax(
        output,
        dim=1
    )

    confidence, pred = torch.max(
        probabilities,
        dim=1
    )

predicted_class = class_names[
    pred.item()
]

print("\nPrediction:", predicted_class)
print(
    "Confidence:",
    f"{confidence.item()*100:.2f}%"
)

# =====================================
# Show Image
# =====================================

plt.imshow(image)
plt.title(
    f"{predicted_class}\n"
    f"{confidence.item()*100:.2f}%"
)
plt.axis("off")
plt.show()