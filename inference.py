# inference.py — Inference pipeline: image → segmentation → flight plan → JSON

"""
Usage
-----
  python inference.py --image path/to/field.png
  python inference.py --image path/to/field.tif --origin_lat 28.70 --origin_lon 77.10
  python inference.py --image img.png --use_tflite        # Edge inference
"""

import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (KERAS_MODEL_PATH, TFLITE_MODEL_PATH, OUTPUT_DIR,
                    IMG_HEIGHT, IMG_WIDTH, NUM_CHANNELS, NUM_CLASSES,
                    PATCH_STRIDE, PIXEL_RESOLUTION_M)
from utils.ndvi import compute_ndvi, ndvi_to_label_mask, build_4channel_input
from utils.path_planning import generate_full_flight_plan, flight_plan_to_json
from utils.visualization import (overlay_mask_on_image, compute_segmentation_metrics,
                                  save_segmentation_png, draw_flight_path,
                                  plot_prediction_dashboard)


# ── Image loading ─────────────────────────────────────────────────────────────────

def load_image_for_inference(path: str) -> np.ndarray:
    """
    Load an image file and return a float32 (H, W, 4) array [0,1].
    Handles: PNG/JPG (RGB → adds synthetic NIR) and GeoTIFF via rasterio.
    """
    ext = os.path.splitext(path)[-1].lower()

    if ext in (".tif", ".tiff"):
        try:
            import rasterio
            with rasterio.open(path) as src:
                bands = src.read()  # shape (C, H, W)
            # Try to find NIR band (band 8 in Sentinel-2)
            if bands.shape[0] >= 4:
                r   = bands[2].astype(np.float32)
                g   = bands[1].astype(np.float32)
                b   = bands[0].astype(np.float32)
                nir = bands[3].astype(np.float32)
                max_v = 10000.0 if r.max() > 255 else 255.0
                return build_4channel_input(r/max_v, g/max_v, b/max_v, nir/max_v)
        except ImportError:
            raise ImportError("pip install rasterio  for GeoTIFF support")

    # Standard RGB image
    try:
        from PIL import Image
        img = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    except ImportError:
        import cv2
        img = cv2.imread(path)[:, :, ::-1].astype(np.float32) / 255.0

    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    nir     = np.clip(g * 1.4 + r * 0.3, 0, 1).astype(np.float32)
    return build_4channel_input(r, g, b, nir)


# ── Patch-based sliding-window inference ─────────────────────────────────────────

def sliding_window_predict(model, image: np.ndarray,
                            patch_h: int = IMG_HEIGHT,
                            patch_w: int = IMG_WIDTH,
                            stride:  int = PATCH_STRIDE,
                            batch_size: int = 16) -> np.ndarray:
    """
    Run the U-Net on overlapping patches and stitch via weighted averaging.

    Returns
    -------
    prob_map : (H, W, C) float32 — class probability map
    """
    import tensorflow as tf
    H, W, _  = image.shape
    prob_sum = np.zeros((H, W, NUM_CLASSES), dtype=np.float32)
    count    = np.zeros((H, W, 1),           dtype=np.float32)

    # Pad image so all patches fit
    pad_h = max(0, patch_h - H % stride) if H % stride else 0
    pad_w = max(0, patch_w - W % stride) if W % stride else 0
    img_pad = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

    patches = []
    coords = []

    for y in range(0, img_pad.shape[0] - patch_h + 1, stride):
        for x in range(0, img_pad.shape[1] - patch_w + 1, stride):
            patch = img_pad[y:y+patch_h, x:x+patch_w]
            # Resize to model input if needed
            if patch.shape[:2] != (patch_h, patch_w):
                continue
            patches.append(patch)
            coords.append((y, x))

    if patches:
        patches_arr = np.array(patches)
        preds = model.predict(patches_arr, batch_size=batch_size, verbose=0)
        
        for (y, x), pred in zip(coords, preds):
            # Clip to original image bounds
            y_end = min(y + patch_h, H)
            x_end = min(x + patch_w, W)
            prob_sum[y:y_end, x:x_end] += pred[:y_end-y, :x_end-x]
            count[y:y_end, x:x_end] += 1.0

    count = np.maximum(count, 1e-6)
    return prob_sum / count


# ── TFLite inference ──────────────────────────────────────────────────────────────

def tflite_predict(tflite_path: str, image: np.ndarray) -> np.ndarray:
    """
    Run inference using a TFLite model (for edge / drone deployment).
    Image will be resized to model's expected input size.
    """
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    inp_det  = interpreter.get_input_details()[0]
    out_det  = interpreter.get_output_details()[0]
    exp_h, exp_w = inp_det["shape"][1], inp_det["shape"][2]

    # Resize if needed
    import cv2
    if image.shape[:2] != (exp_h, exp_w):
        image = cv2.resize(image, (exp_w, exp_h), interpolation=cv2.INTER_LINEAR)

    inp = np.expand_dims(image, 0).astype(np.float32)
    interpreter.set_tensor(inp_det["index"], inp)
    interpreter.invoke()
    pred = interpreter.get_tensor(out_det["index"])[0]  # (H, W, C)
    return pred


# ── Full inference pipeline ───────────────────────────────────────────────────────

def run_inference(image_path: str,
                  model_path: str       = KERAS_MODEL_PATH,
                  use_tflite: bool      = False,
                  origin_gps: tuple     = None,
                  pixel_res_m: float    = PIXEL_RESOLUTION_M,
                  save_outputs: bool    = True,
                  output_dir: str       = OUTPUT_DIR) -> dict:
    """
    End-to-end inference: image → segmentation mask → prescription map → JSON.

    Parameters
    ----------
    image_path  : path to input image
    model_path  : path to .keras or .tflite model
    use_tflite  : use TFLite model for edge inference
    origin_gps  : (lat, lon) of top-left corner (optional, for GPS waypoints)
    pixel_res_m : metres per pixel
    save_outputs: save all artefacts to output_dir
    output_dir  : directory for saved outputs

    Returns
    -------
    dict with: mask, probabilities, ndvi, flight_plan_json, metrics (if gt)
    """
    import tensorflow as tf
    os.makedirs(output_dir, exist_ok=True)

    print(f"[INFO] Loading image: {image_path}")
    image = load_image_for_inference(image_path)
    H, W  = image.shape[:2]

    # ── NDVI from loaded image ─────────────────────────────────────────────────
    nir  = image[..., 3]
    red  = image[..., 0]
    ndvi = compute_ndvi(nir, red)

    # ── Model inference ────────────────────────────────────────────────────────
    if use_tflite:
        print(f"[INFO] TFLite inference: {TFLITE_MODEL_PATH}")
        prob_map = tflite_predict(TFLITE_MODEL_PATH, image)
    else:
        print(f"[INFO] Loading Keras model: {model_path}")
        if not os.path.exists(model_path):
            print("[WARN] Trained model not found -> using random weights for demo")
            model = build_demo_model()
        else:
            model = tf.keras.models.load_model(model_path, compile=False)
        prob_map = sliding_window_predict(model, image)

    pred_mask = np.argmax(prob_map, axis=-1).astype(np.uint8)

    # ── Confidence map ─────────────────────────────────────────────────────────
    confidence = np.max(prob_map, axis=-1)

    # ── Path planning ──────────────────────────────────────────────────────────
    print("[INFO] Generating drone flight plan ...")
    flight_plan = generate_full_flight_plan(
        pred_mask, pixel_res_m=pixel_res_m, origin_gps=origin_gps)
    plan_json   = flight_plan_to_json(flight_plan)

    # ── Save artefacts ─────────────────────────────────────────────────────────
    result = {
        "image_path":   image_path,
        "image_shape":  list(image.shape),
        "ndvi_stats":   {
            "min":  float(ndvi.min()),
            "max":  float(ndvi.max()),
            "mean": float(ndvi.mean()),
            "std":  float(ndvi.std()),
        },
        "class_pixel_counts": {
            "Non-Crop": int((pred_mask == 0).sum()),
            "Healthy":  int((pred_mask == 1).sum()),
            "Stressed": int((pred_mask == 2).sum()),
        },
        "flight_plan": plan_json,
    }

    if save_outputs:
        base = os.path.splitext(os.path.basename(image_path))[0]
        # Segmentation PNG
        seg_path = os.path.join(output_dir, f"{base}_segmentation.png")
        save_segmentation_png(pred_mask, seg_path)

        # Flight path overlay
        rgb_img   = image[..., :3]
        overlay   = overlay_mask_on_image(rgb_img, pred_mask)
        path_vis  = draw_flight_path(overlay, flight_plan)
        fp_path   = os.path.join(output_dir, f"{base}_flight_path.png")
        try:
            from PIL import Image as PILImage
            PILImage.fromarray(path_vis).save(fp_path)
        except Exception:
            pass

        # JSON prescription map
        json_path = os.path.join(output_dir, f"{base}_prescription.json")
        flight_plan_to_json(flight_plan, json_path)

        result["output_segmentation"] = seg_path
        result["output_flight_path"]  = fp_path
        result["output_prescription"] = json_path

        print(f"\n[RESULT] Stress coverage  : {plan_json['summary']['stressed_area_pct']} %")
        print(f"[RESULT] Waypoints         : {plan_json['summary']['total_waypoints']}")
        print(f"[RESULT] Est. flight time  : {plan_json['summary']['estimated_time_min']} min")
        print(f"[RESULT] Outputs saved to  : {output_dir}")

    return result


# ── Demo model (untrained, for pipeline testing) ──────────────────────────────────

def build_demo_model():
    """Returns a compiled but un-trained model for pipeline smoke-testing."""
    from models.unet import build_unet
    from models.losses import combined_loss, mean_iou
    import tensorflow as tf
    model = build_unet()
    model.compile(optimizer="adam", loss=combined_loss(), metrics=[mean_iou()])
    return model


# ── CLI ───────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image",      type=str, required=True)
    p.add_argument("--model",      type=str, default=KERAS_MODEL_PATH)
    p.add_argument("--use_tflite", action="store_true")
    p.add_argument("--origin_lat", type=float, default=None)
    p.add_argument("--origin_lon", type=float, default=None)
    p.add_argument("--pixel_res",  type=float, default=PIXEL_RESOLUTION_M)
    p.add_argument("--out_dir",    type=str,   default=OUTPUT_DIR)
    return p.parse_args()


if __name__ == "__main__":
    args   = parse_args()
    origin = (args.origin_lat, args.origin_lon) \
             if args.origin_lat and args.origin_lon else None
    result = run_inference(
        image_path  = args.image,
        model_path  = args.model,
        use_tflite  = args.use_tflite,
        origin_gps  = origin,
        pixel_res_m = args.pixel_res,
        output_dir  = args.out_dir,
    )
    print("\n-- Summary -------------------------------------------")
    print(json.dumps(result["flight_plan"]["summary"], indent=2))
