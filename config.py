# config.py — Central configuration for Agri-Drone Pipeline

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")
MODEL_DIR   = os.path.join(BASE_DIR, "outputs", "models")
LOG_DIR     = os.path.join(BASE_DIR, "outputs", "logs")

for d in [DATA_DIR, OUTPUT_DIR, MODEL_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Image / Patch Settings ─────────────────────────────────────────────────────
IMG_HEIGHT   = 256          # Input patch height (pixels)
IMG_WIDTH    = 256          # Input patch width  (pixels)
NUM_CHANNELS = 4            # R, G, B, NIR  (Sentinel-2 bands)
NUM_CLASSES  = 3            # 0=Non-Crop  1=Healthy  2=Stressed
PATCH_STRIDE = 128          # Overlap stride for sliding-window inference

# Class label mapping
CLASS_LABELS = {0: "Non-Crop", 1: "Healthy", 2: "Stressed"}
CLASS_COLORS = {
    0: (128, 128, 128),   # Grey  — Non-Crop
    1: (0,   200,  0),    # Green — Healthy
    2: (255,  50, 50),    # Red   — Stressed
}

# ── NDVI Thresholds ────────────────────────────────────────────────────────────
NDVI_NON_CROP_MAX =  0.2   # NDVI < 0.2  → Non-Crop (bare soil / water)
NDVI_STRESSED_MAX =  0.45  # 0.2 ≤ NDVI < 0.45 → Stressed vegetation
# NDVI ≥ 0.45 → Healthy

# ── Training Hyperparameters ───────────────────────────────────────────────────
BATCH_SIZE    = 16
EPOCHS        = 50
LEARNING_RATE = 1e-4
VAL_SPLIT     = 0.15
TEST_SPLIT    = 0.10
RANDOM_SEED   = 42

# ── U-Net Architecture ─────────────────────────────────────────────────────────
UNET_FILTERS       = [64, 128, 256, 512]   # Filters per encoder stage
DROPOUT_RATE       = 0.3
USE_BATCH_NORM     = True

# ── Path Planning ──────────────────────────────────────────────────────────────
DRONE_SPEED_MS        = 5.0    # m/s
DRONE_ALTITUDE_M      = 30.0   # metres AGL
COVERAGE_WIDTH_M      = 10.0   # Spray swath width
PIXEL_RESOLUTION_M    = 0.5    # metres per pixel (adjust to dataset)
MIN_STRESSED_PATCH_PX = 100    # Ignore stressed blobs smaller than this

# ── Export / Deployment ────────────────────────────────────────────────────────
TFLITE_MODEL_PATH = os.path.join(MODEL_DIR, "unet_agri.tflite")
ONNX_MODEL_PATH   = os.path.join(MODEL_DIR, "unet_agri.onnx")
KERAS_MODEL_PATH  = os.path.join(MODEL_DIR, "unet_agri.keras")

# ── API Server ─────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 5000
MAX_UPLOAD_MB = 50
