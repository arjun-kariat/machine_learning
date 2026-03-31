import torch
from PIL import Image
from app.model import SimpleCNN
from app.preprocess import preprocess

# Load model
model = SimpleCNN()
model.load_state_dict(torch.load("saved_model/model.pth"))
model.eval()

# Load image
image = Image.open("cat.4001.jpg").convert("RGB")
tensor = preprocess(image)

# Predict
output = model(tensor)
prediction = torch.argmax(output, dim=1).item()

print("Prediction:", "Cat 🐱" if prediction == 0 else "Dog 🐶")
