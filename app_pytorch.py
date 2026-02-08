from flask import Flask, render_template, request, jsonify
import os
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from werkzeug.utils import secure_filename
import torch.nn as nn
import torchvision.models as models

app = Flask(__name__)

# Load the trained model (we'll need to create/train this first)
# For now, let's create a simple model structure
def create_model():
    model = models.mobilenet_v2(pretrained=True)
    model.classifier[1] = nn.Linear(model.last_channel, 6)  # 6 classes
    return model

model = create_model()
# Note: You'll need to train this model first or load pre-trained weights

# Define upload folder
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Class labels
CLASS_LABELS = ["Dermatitis", "Fungal Infections", "Healthy", "Hypersensitivity", "Demodicosis", "Ringworm"]

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.route("/", methods=["GET", "POST"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(file.filename))
    file.save(filepath)

    # Preprocess image
    image = Image.open(filepath).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)

    # Predict
    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)
        result = CLASS_LABELS[predicted.item()]

    return jsonify({"prediction": result})

if __name__ == "__main__":
    app.run(debug=True)
