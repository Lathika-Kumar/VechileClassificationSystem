# VehicleAI — Explainable Vehicle Type Classification System

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)
![Bootstrap](https://img.shields.io/badge/Bootstrap-5.3-7952b3?logo=bootstrap&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-41%20Passed-22c55e)

An explainable, full-stack deep learning web application for classifying uploaded vehicle images across five categories (**Ambulance**, **Bike**, **Bus**, **Car**, and **Truck**) using PyTorch CNNs, **Grad-CAM** visual explanations, **SQLite** prediction history, and a responsive **Bootstrap 5 + Chart.js** analytics dashboard.

---

## Key Features

- **Multi-Architecture Deep Learning:** Supports `resnet18`, `mobilenet_v3_small`, `mobilenet_v3_large`, and `efficientnet_b0` via architecture-aware checkpoint loading (`models/model_loader.py`).
- **Flexible Image Input:** Supports **drag-and-drop**, **standard file browsing**, and **clipboard image paste** (`Ctrl + V` on Windows/Linux, `Cmd + V` on macOS) with live preview and clear/replace controls.
- **Calibrated Confidence & Uncertainty Handling:** Reports Top-3 class probabilities, millisecond inference timing, and configurable confidence thresholds (`>= 85%` High, `65–85%` Moderate, `< 65%` Low/Uncertain) without ever falling back to random predictions.
- **Grad-CAM Visual Explainability:** Automatically hooks the final convolutional block (`layer4[-1]` or `features[-1]`) to generate side-by-side Original, Heatmap, and Overlay visualizations.
- **SQLite Prediction History:** Persists predictions with parameterized search, vehicle/model/confidence/date filters, sorting, pagination, CSV export, and safe managed-asset deletion.
- **Overview Dashboard & Model Analytics:** Live SQLite KPIs and Chart.js visualizations (`/dashboard`), plus real test evaluation metrics, confusion matrices, and training curves (`/analytics`).
- **Security & Reliability:** Environment-based configuration (`.env`), `secure_filename` upload handling, Pillow `img.verify()` integrity validation, max upload size enforcement (`10 MB` default), and path-traversal protection.

---

## Explainable AI (Grad-CAM) Showcase

Every classification generates a class activation heatmap showing which image regions contributed most to the predicted vehicle class:

![Grad-CAM Visual Explainability Showcase](docs/images/gradcam_showcase.png)

---

## Model Evaluation & Comparison

Models were trained and evaluated using a leakage-free split (`train=585`, `validation=147`, `test=181`) after SHA-256 deduplication between `dataset/train/` and `dataset/test/`:

| Group | Model | Best Val Acc | Test Acc | Macro F1 | Avg Inference (ms/img) | Size (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Trained | **efficientnet_b0** | **91.84%** | **90.06%** | **90.16%** | 30.244 | 15.60 |
| Trained | **resnet18** | 91.16% | 88.95% | 89.09% | 30.589 | 42.72 |
| Trained | **mobilenet_v3_large** | 84.35% | 79.56% | 80.22% | 17.745 | 16.25 |
| Trained | **mobilenet_v3_small** | 75.51% | 69.61% | 69.42% | 6.365 | 5.94 |
| Baseline | **baseline_resnet18** (`vehicle_classifier.pth`) | N/A | 91.71% | 91.71% | 30.908 | 42.72 |

### Model Comparison & Training Curves

| Architecture Comparison | EfficientNet-B0 Training & Validation |
| :---: | :---: |
| ![Model Comparison](artifacts/model_comparison.png) | ![EfficientNet-B0 Training Curves](artifacts/history_efficientnet_b0.png) |

### Confusion Matrix (`efficientnet_b0`)

![EfficientNet-B0 Confusion Matrix](artifacts/confusion_matrix_efficientnet_b0.png)

---

## System Architecture

```text
Uploaded / Pasted Image (JPG / JPEG / PNG)
   │
   ▼
[1. Security & Validation]  (Extension check, secure_filename, PIL img.verify(), size limit)
   │
   ▼
[2. Preprocessing & CNN]    (224×224 Resize, ImageNet Normalize, PyTorch Softmax + Top-3)
   │
   ▼
[3. Grad-CAM Explainability] (Hook target conv layer → Heatmap + Overlay PNGs in static/)
   │
   ▼
[4. SQLite Persistence]     (Store metadata & relative asset refs in instance/predictions.db)
   │
   ▼
[5. Web Dashboard]          (/dashboard, /classify, /history, /analytics, /about)
```

---

## Project Structure

```text
vechile_project/
├── app.py                        # Flask application factory and HTTP routes
├── config.py                     # Environment-based configuration
├── requirements.txt              # Python dependencies
├── .env.example                  # Sample environment variables
├── .gitignore
├── README.md
├── vehicle_classifier.pth        # Baseline ResNet18 checkpoint (gitignored)
├── models/
│   ├── __init__.py
│   ├── model_loader.py           # Architecture-aware checkpoint loader
│   ├── classifier.py             # Preprocessing, Top-3 inference, uncertainty status
│   └── gradcam.py                # Grad-CAM heatmap & overlay generator
├── training/
│   ├── __init__.py
│   ├── dataset.py                # Leakage-free stratified train/val split & augmentation
│   ├── train.py                  # Transfer learning, LR scheduling, early stopping
│   └── evaluate.py               # Test evaluation, confusion matrices & model comparison
├── database/
│   ├── __init__.py
│   └── models.py                 # SQLite schema, constraints & indexes
├── services/
│   ├── __init__.py
│   ├── prediction_service.py     # Upload validation → inference → Grad-CAM → DB pipeline
│   ├── history_service.py        # Parameterized search, filtering, CSV export, safe delete
│   └── analytics_service.py      # Live SQLite stats & Phase 3 evaluation artifact loader
├── templates/
│   ├── base.html                 # Sidebar layout, mobile offcanvas, dark/light theme, toasts
│   ├── dashboard.html            # Overview KPIs & Chart.js analytics
│   ├── classify.html             # Drag-and-drop, Ctrl+V paste, Top-3 chart & Grad-CAM tabs
│   ├── history.html              # Searchable/filterable prediction history
│   ├── prediction_detail.html    # Persistent historical prediction details
│   ├── analytics.html            # Model evaluation metrics, curves & confusion matrices
│   └── about.html                # Architecture overview & workflow diagram
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   ├── js/classify_upload.js     # Shared drag-and-drop, file input & Ctrl+V clipboard handler
│   └── images/gradcam/           # Runtime-generated Grad-CAM visualizations
├── docs/images/                  # Documentation showcase images
├── artifacts/                    # Saved evaluation JSONs & PNG plots
└── tests/                        # Automated pytest suite (41 tests)
```

---

## Installation & Environment Setup

1. **Clone the repository & install dependencies:**
   ```powershell
   git clone https://github.com/Lathika-Kumar/VechileClassificationSystem.git
   cd VechileClassificationSystem
   pip install -r requirements.txt
   ```

2. **Configure environment variables (recommended for production):**
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` to configure `SECRET_KEY`, `MODEL_PATH`, `MAX_UPLOAD_MB`, or confidence thresholds:
   ```ini
   SECRET_KEY=your-long-random-secret-key
   FLASK_DEBUG=false
   MODEL_PATH=vehicle_classifier.pth
   HIGH_CONFIDENCE_THRESHOLD=0.85
   MEDIUM_CONFIDENCE_THRESHOLD=0.65
   ```

---

## Dataset Preparation & Model Training

The dataset in `dataset/train/` and `dataset/test/` uses five class directories (`ambulance`, `bike`, `bus`, `car`, `truck`). `training/dataset.py` automatically verifies every image via Pillow regardless of file extension and deduplicates any SHA-256 matches between `dataset/train/` and `dataset/test/` to prevent data leakage.

- **Train all four architectures:**
  ```powershell
  python -m training.train --models resnet18 mobilenet_v3_small mobilenet_v3_large efficientnet_b0 --epochs 8 --batch-size 32 --lr 0.0003 --patience 3
  ```
- **Evaluate the baseline checkpoint:**
  ```powershell
  python -m training.evaluate --checkpoint vehicle_classifier.pth --name baseline_resnet18
  ```
- **Evaluate trained checkpoints and generate the comparison report:**
  ```powershell
  python -m training.evaluate --models resnet18 mobilenet_v3_small mobilenet_v3_large efficientnet_b0 --compare
  ```

---

## Running the Application

Start the Flask server:
```powershell
python app.py
```

Open your browser to:
- **Dashboard:** `http://127.0.0.1:5000/dashboard`
- **Classify Image:** `http://127.0.0.1:5000/classify`
- **Prediction History:** `http://127.0.0.1:5000/history`
- **Model Analytics:** `http://127.0.0.1:5000/analytics`
- **About System:** `http://127.0.0.1:5000/about`
- **Health Check:** `http://127.0.0.1:5000/health`

To run with a newly trained checkpoint (e.g. `efficientnet_b0`):
```powershell
$env:MODEL_PATH="artifacts/checkpoints/efficientnet_b0_best.pth"; python app.py
```

---

## Running Automated Tests

```powershell
python -m pytest tests/ -v
```

---

## Troubleshooting

- **Model unavailable (`503` on `/health`):** Verify `MODEL_PATH` points to an existing `.pth` checkpoint whose `classes` match `('ambulance', 'bike', 'bus', 'car', 'truck')`.
- **Upload rejected:** Ensure the file is a valid `.jpg`, `.jpeg`, or `.png` under `MAX_UPLOAD_MB` (default `10 MB`).
- **Analytics page shows unavailable:** Run `python -m training.evaluate --compare` to populate `artifacts/`.
