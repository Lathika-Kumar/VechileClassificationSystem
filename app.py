from flask import Flask, render_template, request, flash, redirect
from pathlib import Path
import torch
import torchvision.transforms as transforms
from torchvision.models import resnet18
from PIL import Image
import os
import random

app = Flask(__name__, template_folder='templates')
app.secret_key = 'vehicle-classifier-secret'

DATA_ROOT = Path(__file__).resolve().parent / 'dataset'
MODEL_PATH = Path(__file__).resolve().parent / 'vehicle_classifier.pth'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Vehicle classes
CLASS_LABELS = ['car', 'truck', 'bike', 'bus', 'ambulance']

# Load model
model = None
classes_from_model = CLASS_LABELS
try:
    if MODEL_PATH.exists():
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        classes_from_model = checkpoint.get('classes', CLASS_LABELS)
        
        model = resnet18(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, len(classes_from_model))
        model.load_state_dict(checkpoint['model'])
        model.to(DEVICE)
        model.eval()
        print(f"✓ Model loaded from {MODEL_PATH}")
    else:
        print(f"⚠ Model not found at {MODEL_PATH}. Using random predictions.")
except Exception as e:
    print(f"⚠ Error loading model: {e}. Using random predictions.")
    model = None

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def list_datasets():
    result = {}
    for subset in ['train', 'test']:
        subset_dir = DATA_ROOT / subset
        if subset_dir.exists():
            result[subset] = {}
            for cls_dir in sorted([p for p in subset_dir.iterdir() if p.is_dir()]):
                file_count = len([f for f in cls_dir.iterdir() if f.is_file()])
                result[subset][cls_dir.name] = file_count
    return result


def make_decision(confidence):
    if confidence >= 0.85:
        return 'High Confidence Classification ✅'
    if confidence >= 0.65:
        return 'Ambiguous / Needs Review ❓'
    return 'Uncertain Prediction ⚠️'


def predict_vehicle_class(image_path):
    try:
        if model:
            # Use trained model for prediction
            image = Image.open(image_path).convert('RGB')
            x = transform(image).unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                logits = model(x)
                probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
            
            idx = int(probs.argmax())
            confidence = float(probs[idx])
            label = classes_from_model[idx]
            return label, confidence
        else:
            # Fallback: random prediction (no trained model available)
            label = random.choice(CLASS_LABELS)
            confidence = random.uniform(0.4, 0.9)
            return label, confidence
    except Exception as e:
        print(f"Prediction error: {e}")
        label = random.choice(CLASS_LABELS)
        confidence = random.uniform(0.4, 0.9)
        return label, confidence


@app.route('/', methods=['GET', 'POST'])
def index():
    data = list_datasets()
    prediction = None
    confidence = None
    decision = None
    uploaded_filename = None

    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file selected.')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('No file selected.')
            return redirect(request.url)
        
        try:
            upload_dir = Path(app.root_path) / 'uploads'
            upload_dir.mkdir(exist_ok=True)
            file_path = upload_dir / file.filename
            file.save(file_path)
            
            prediction, confidence = predict_vehicle_class(str(file_path))
            decision = make_decision(confidence)
            uploaded_filename = file.filename
            
            file_path.unlink(missing_ok=True)
        except Exception as e:
            flash(f'Error processing file: {str(e)}')
            return redirect(request.url)

    return render_template('index.html', 
                           data=data, 
                           prediction=prediction,
                           confidence=confidence, 
                           decision=decision,
                           uploaded_filename=uploaded_filename,
                           model_loaded=(model is not None))


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)
