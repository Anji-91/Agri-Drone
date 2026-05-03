# 🚁 Agri-Drone: Precision Agriculture Platform

> **Satellite-to-Drone Automated Crop Health Segmentation & Path Planning**
> Domain: Satellite Imagery Analysis · Computer Vision · Green Tech

---

## 📐 Architecture Overview

```text
Sentinel-2 GeoTIFF / RGB Image
         │
         ▼
  ┌─────────────────┐
  │  NDVI Calculator│  →  Calculates Vegetation Index Map
  └────────┬────────┘
           │  4-channel input (R, G, B, NIR)
           ▼
  ┌─────────────────────────────┐
  │     Attention U-Net         │
  │  Encoder (4 stages)         │
  │  Attention Gates in Decoder │
  │  Focuses only on crops      │
  └────────────┬────────────────┘
               │
               ▼
  ┌──────────────────────────┐
  │  Segmentation Mask       │  → 0=Non-Crop, 1=Healthy, 2=Stressed
  └──────────┬───────────────┘
             │
             ▼
  ┌──────────────────────────┐
  │  Path Planner            │
  │  • Stressed blob detection │
  │  • Lawnmower waypoints   │
  │  • GPS coordinates       │
  └──────────┬───────────────┘
             │
             ▼
  ┌──────────────────────────┐
  │  Prescription Map (JSON) │  → Upload to Drone Autopilot
  └──────────────────────────┘
```

---

## 📁 Project Structure

```text
agri_drone/
├── api/
│   └── app.py             # Flask REST API (runs on port 5000)
├── models/
│   ├── unet.py            # Attention U-Net architecture
│   └── losses.py          # Custom Dice + Focal loss
├── utils/
│   ├── ndvi.py            # Vegetation indices calculators
│   └── path_planning.py   # Boustrophedon flight path generation
├── ui/                    # Frontend UI Dashboard Assets
├── inference.py           # Core ML inference pipeline
├── train.py               # Model training script
└── config.py              # Hyperparameters and path configurations
```

---

## 🚀 Quick Start

### 1. Install dependencies
Ensure you have the required libraries installed:
```bash
pip install -r requirements.txt
```

### 2. Start the API Server
Run the Flask server (runs on `localhost:5000` by default):
```bash
python api/app.py
```

### 3. Open the Dashboard
Navigate to the following URL in your browser to access the beautiful Glassmorphism UI:
```text
http://127.0.0.1:5000
```

---

## 🧠 Model Details & Hyperparameters

| Component        | Detail                                      |
|------------------|---------------------------------------------|
| **Architecture** | Attention U-Net                             |
| **Input Shape**  | 256 × 256 × 4 (R, G, B, NIR)                |
| **Dataset**      | Drone Camera Image Dataset (Agriculture)    |
| **Loss**         | Dice Loss + Focal Loss (Combined)           |
| **Optimizer**    | Adam (LR: 1e-4)                             |
| **Parameters**   | ~31 Million                                 |
| **Metrics**      | Mean IoU, Pixel Accuracy                    |

---

## 🌍 Why It Matters (The Impact)
Traditional farming relies on blanket spraying of pesticides and fertilizers, which is expensive and environmentally harmful. This software automates the inspection of massive fields, pinpointing exact GPS coordinates of sick crops so drones can perform **targeted spraying**. This reduces chemical usage, saves farmers money, and protects the ecosystem.
