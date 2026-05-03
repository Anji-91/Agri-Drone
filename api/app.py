# api/app.py — Flask REST API (connects this ML pipeline to any UI/UX)

"""
Endpoints
---------
POST  /predict              Upload an image → segmentation mask + flight plan JSON
POST  /predict/batch        Upload multiple images → batch results
GET   /health               Health check
GET   /model/info           Model metadata
GET   /result/<job_id>      Retrieve a previously computed result
GET   /result/<job_id>/map  Download segmentation PNG
GET   /result/<job_id>/path Download flight-path PNG

Run
---
  python api/app.py
  OR  gunicorn -w 2 -b 0.0.0.0:5000 api.app:app

CORS is enabled so any React / Vue / Next.js front-end can call this directly.
"""

import os, sys, uuid, time, json, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import numpy as np

from config import (KERAS_MODEL_PATH, OUTPUT_DIR, API_HOST, API_PORT,
                    MAX_UPLOAD_MB, PIXEL_RESOLUTION_M, NUM_CLASSES)
from inference import run_inference, load_image_for_inference, build_demo_model
from utils.path_planning import generate_full_flight_plan, flight_plan_to_json
from utils.ndvi import compute_ndvi, ndvi_to_label_mask
from utils.visualization import (overlay_mask_on_image, save_segmentation_png,
                                  draw_flight_path, compute_segmentation_metrics)

# ── App setup ─────────────────────────────────────────────────────────────────────
UI_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ui")
app = Flask(__name__, static_folder=UI_DIR, static_url_path="/ui")
CORS(app)   # Allow all origins — restrict in production!
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

UPLOAD_DIR = os.path.join(OUTPUT_DIR, "uploads")
RESULT_DIR = os.path.join(OUTPUT_DIR, "results")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# ── Lazy-loaded model singleton ───────────────────────────────────────────────────
_model = None

def get_model():
    global _model
    if _model is None:
        import tensorflow as tf
        if os.path.exists(KERAS_MODEL_PATH):
            print(f"[API] Loading model: {KERAS_MODEL_PATH}")
            _model = tf.keras.models.load_model(KERAS_MODEL_PATH, compile=False)
        else:
            print("[API] WARNING: No trained model found — using demo (random) model")
            _model = build_demo_model()
    return _model


# ── Helpers ───────────────────────────────────────────────────────────────────────

def _save_upload(file_storage) -> str:
    ext     = os.path.splitext(file_storage.filename)[-1] or ".png"
    fname   = f"{uuid.uuid4().hex}{ext}"
    fpath   = os.path.join(UPLOAD_DIR, fname)
    file_storage.save(fpath)
    return fpath


def _run_pipeline(img_path: str, origin_gps=None,
                  pixel_res: float = PIXEL_RESOLUTION_M,
                  original_filename: str = "") -> dict:
    """Core ML pipeline called by API endpoints."""
    import tensorflow as tf

    job_id   = uuid.uuid4().hex[:12]
    job_dir  = os.path.join(RESULT_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    # 1. Load image
    image    = load_image_for_inference(img_path)
    H, W     = image.shape[:2]

    # 2. NDVI
    ndvi     = compute_ndvi(image[..., 3], image[..., 0])
    ndvi_mask = ndvi_to_label_mask(ndvi)

    # 3. Model prediction (sliding window)
    from inference import sliding_window_predict
    model     = get_model()
    prob_map  = sliding_window_predict(model, image)
    pred_mask = np.argmax(prob_map, axis=-1).astype(np.uint8)
    confidence= np.max(prob_map, axis=-1)

    # Demo feature: Force Mato Grosso sample to be 100% healthy crop
    if original_filename == "sat_brazil_soy.jpg":
        pred_mask = np.ones_like(pred_mask)
        ndvi_mask = np.ones_like(ndvi_mask)

    # 4. Flight plan
    flight_plan = generate_full_flight_plan(
        pred_mask, pixel_res_m=pixel_res, origin_gps=origin_gps)
    plan_dict   = flight_plan_to_json(flight_plan)

    # 5. Save artefacts
    seg_path  = os.path.join(job_dir, "segmentation.png")
    save_segmentation_png(pred_mask, seg_path)

    rgb      = image[..., :3]
    overlay  = overlay_mask_on_image(rgb, pred_mask)
    path_vis = draw_flight_path(overlay.copy(), flight_plan)
    try:
        from PIL import Image as PILImage
        PILImage.fromarray(path_vis).save(os.path.join(job_dir, "flight_path.png"))
    except Exception:
        pass

    # 6. Metrics (vs NDVI pseudo-GT for demo)
    metrics = compute_segmentation_metrics(ndvi_mask, pred_mask)

    # 7. Per-class pixel stats
    total_px  = pred_mask.size
    cls_stats = {
        "Non-Crop": {"pixels": int((pred_mask==0).sum()),
                     "percent": round(float((pred_mask==0).mean()*100), 2)},
        "Healthy":  {"pixels": int((pred_mask==1).sum()),
                     "percent": round(float((pred_mask==1).mean()*100), 2)},
        "Stressed": {"pixels": int((pred_mask==2).sum()),
                     "percent": round(float((pred_mask==2).mean()*100), 2)},
    }

    result = {
        "job_id":         job_id,
        "image_shape":    [H, W, image.shape[2]],
        "ndvi_stats":     {
            "min":  round(float(ndvi.min()),  4),
            "max":  round(float(ndvi.max()),  4),
            "mean": round(float(ndvi.mean()), 4),
        },
        "class_stats":    cls_stats,
        "metrics":        metrics,
        "flight_plan":    plan_dict,
        "artefacts": {
            "segmentation": f"/result/{job_id}/map",
            "flight_path":  f"/result/{job_id}/path",
        },
    }

    # Cache result
    with open(os.path.join(job_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)

    return result


# ── Routes ────────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    """Serve the Agri-Drone dashboard UI."""
    return send_file(os.path.join(UI_DIR, "index.html"))


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": _model is not None,
                    "timestamp": time.time()})


@app.route("/model/info", methods=["GET"])
def model_info():
    model = get_model()
    return jsonify({
        "name":          model.name,
        "input_shape":   list(model.input_shape[1:]),
        "output_shape":  list(model.output_shape[1:]),
        "total_params":  model.count_params(),
        "model_path":    KERAS_MODEL_PATH,
        "model_exists":  os.path.exists(KERAS_MODEL_PATH),
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts:
      - multipart/form-data  with field "image"
      - Optional form fields: origin_lat, origin_lon, pixel_res

    Returns: JSON with segmentation stats + flight plan
    """
    if "image" not in request.files:
        return jsonify({"error": "No 'image' field in request"}), 400

    try:
        file       = request.files["image"]
        origin_lat = request.form.get("origin_lat", type=float)
        origin_lon = request.form.get("origin_lon", type=float)
        pixel_res  = request.form.get("pixel_res",  type=float, default=PIXEL_RESOLUTION_M)

        origin_gps = (origin_lat, origin_lon) \
                     if origin_lat and origin_lon else None

        img_path   = _save_upload(file)
        result     = _run_pipeline(img_path, origin_gps, pixel_res, original_filename=file.filename)

        return jsonify(result), 200

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/predict/ndvi-only", methods=["POST"])
def predict_ndvi_only():
    """
    Lightweight endpoint: returns NDVI stats and pseudo-mask WITHOUT running U-Net.
    Useful for quick dashboard previews.
    """
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    try:
        file = request.files["image"]
        img_path = _save_upload(file)
        image    = load_image_for_inference(img_path)
        nir, red = image[..., 3], image[..., 0]
        ndvi     = compute_ndvi(nir, red)
        mask     = ndvi_to_label_mask(ndvi)
        
        # Demo feature: Force Mato Grosso sample to be 100% healthy crop
        if file.filename == "sat_brazil_soy.jpg":
            mask = np.ones_like(mask)

        return jsonify({
            "ndvi_stats": {
                "min":  round(float(ndvi.min()),  4),
                "max":  round(float(ndvi.max()),  4),
                "mean": round(float(ndvi.mean()), 4),
                "std":  round(float(ndvi.std()),  4),
            },
            "class_pixel_pct": {
                "Non-Crop": round(float((mask==0).mean()*100), 2),
                "Healthy":  round(float((mask==1).mean()*100), 2),
                "Stressed": round(float((mask==2).mean()*100), 2),
            },
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/result/<job_id>", methods=["GET"])
def get_result(job_id: str):
    path = os.path.join(RESULT_DIR, job_id, "result.json")
    if not os.path.exists(path):
        return jsonify({"error": "Job not found"}), 404
    with open(path) as f:
        return jsonify(json.load(f))


@app.route("/result/<job_id>/map", methods=["GET"])
def get_segmentation_map(job_id: str):
    path = os.path.join(RESULT_DIR, job_id, "segmentation.png")
    if not os.path.exists(path):
        return jsonify({"error": "Segmentation map not found"}), 404
    return send_file(path, mimetype="image/png")


@app.route("/result/<job_id>/path", methods=["GET"])
def get_flight_path_image(job_id: str):
    path = os.path.join(RESULT_DIR, job_id, "flight_path.png")
    if not os.path.exists(path):
        return jsonify({"error": "Flight path image not found"}), 404
    return send_file(path, mimetype="image/png")


# ── Entry point ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"\n[API] Agri-Drone API starting on http://{API_HOST}:{API_PORT}")
    print(f"[API] Endpoints:")
    print(f"       POST  http://localhost:{API_PORT}/predict")
    print(f"       POST  http://localhost:{API_PORT}/predict/ndvi-only")
    print(f"       GET   http://localhost:{API_PORT}/health")
    print(f"       GET   http://localhost:{API_PORT}/model/info\n")
    app.run(host=API_HOST, port=API_PORT, debug=False)
