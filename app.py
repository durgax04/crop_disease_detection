from flask import Flask, request, jsonify
import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn
from flask_cors import CORS
import json

app = Flask(__name__)
CORS(app)

classes = json.load(open("classes.json"))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=None)  
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load("plant_model.pth", map_location=device))
model = model.to(device)
model.eval()

test_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
])

@app.route("/")
def home():
    return "Crop Disease API Running! on /predict"

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["file"]
    image = Image.open(file.stream).convert("RGB")
    image = test_transform(image).unsqueeze(0).to(device) 
    
    with torch.no_grad():
        output = model(image)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        _, pred = torch.max(output, 1)
    
    confidence = probabilities[pred.item()].item() * 100
    
    return jsonify({
        "disease": classes[pred.item()],
        "confidence": f"{confidence:.1f}%"
    })

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)
