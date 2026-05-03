# export_model.py — Export trained Keras model → TFLite + ONNX

"""
Usage
-----
  python export_model.py                         # Export best model to TFLite + ONNX
  python export_model.py --format tflite         # TFLite only
  python export_model.py --format onnx           # ONNX only
  python export_model.py --quantize              # Post-training quantisation (INT8)
"""

import os, sys, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (KERAS_MODEL_PATH, TFLITE_MODEL_PATH, ONNX_MODEL_PATH,
                    MODEL_DIR, IMG_HEIGHT, IMG_WIDTH, NUM_CHANNELS)


# ── TFLite export ─────────────────────────────────────────────────────────────────

def export_tflite(keras_model_path: str = KERAS_MODEL_PATH,
                  tflite_path:       str = TFLITE_MODEL_PATH,
                  quantize:          bool = False) -> str:
    """
    Convert .keras → .tflite.
    With quantize=True applies full-integer post-training quantisation
    (reduces model to ~4× smaller, suitable for Raspberry Pi / Jetson Nano).
    """
    import tensorflow as tf

    print(f"[TFLite] Loading: {keras_model_path}")
    model = tf.keras.models.load_model(keras_model_path, compile=False)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    if quantize:
        print("[TFLite] Applying INT8 post-training quantisation ...")
        # Representative dataset for calibration
        def representative_data_gen():
            rng = np.random.default_rng(0)
            for _ in range(100):
                img = rng.random((1, IMG_HEIGHT, IMG_WIDTH, NUM_CHANNELS),
                                  dtype=np.float32)
                yield [img]

        converter.representative_dataset     = representative_data_gen
        converter.target_spec.supported_ops  = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type       = tf.uint8
        converter.inference_output_type      = tf.uint8

    tflite_model = converter.convert()

    os.makedirs(os.path.dirname(tflite_path), exist_ok=True)
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    size_mb = os.path.getsize(tflite_path) / 1e6
    print(f"[TFLite] Saved -> {tflite_path}  ({size_mb:.2f} MB)")
    return tflite_path


# ── ONNX export ───────────────────────────────────────────────────────────────────

def export_onnx(keras_model_path: str = KERAS_MODEL_PATH,
                onnx_path:        str = ONNX_MODEL_PATH,
                opset:            int = 13) -> str:
    """
    Convert .keras → .onnx using tf2onnx.
    Install with:  pip install tf2onnx onnx onnxruntime
    """
    try:
        import tf2onnx
        import tensorflow as tf
    except ImportError:
        print("[ONNX] tf2onnx not installed — skipping ONNX export.")
        print("       pip install tf2onnx onnx onnxruntime")
        return None

    print(f"[ONNX] Loading: {keras_model_path}")
    model = tf.keras.models.load_model(keras_model_path, compile=False)

    input_sig = [tf.TensorSpec(
        shape=(None, IMG_HEIGHT, IMG_WIDTH, NUM_CHANNELS),
        dtype=tf.float32, name="input_image")]

    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    model_proto, _ = tf2onnx.convert.from_keras(
        model, input_signature=input_sig,
        opset=opset, output_path=onnx_path)

    size_mb = os.path.getsize(onnx_path) / 1e6
    print(f"[ONNX] Saved -> {onnx_path}  ({size_mb:.2f} MB)")
    return onnx_path


# ── Validate TFLite model ─────────────────────────────────────────────────────────

def validate_tflite(tflite_path: str = TFLITE_MODEL_PATH) -> dict:
    """
    Run a single forward pass through the TFLite model and return shape info.
    """
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_path=tflite_path)
    interp.allocate_tensors()

    inp_det  = interp.get_input_details()[0]
    out_det  = interp.get_output_details()[0]

    inp_shape = list(inp_det["shape"])
    H, W      = inp_shape[1], inp_shape[2]

    dummy = np.random.rand(*inp_shape).astype(np.float32)
    interp.set_tensor(inp_det["index"], dummy)
    interp.invoke()
    pred  = interp.get_tensor(out_det["index"])

    info = {
        "input_shape":  inp_shape,
        "output_shape": list(pred.shape),
        "input_dtype":  str(inp_det["dtype"]),
        "output_dtype": str(out_det["dtype"]),
        "output_min":   float(pred.min()),
        "output_max":   float(pred.max()),
        "prob_sum_ok":  bool(np.allclose(pred.sum(axis=-1), 1.0, atol=0.01)),
    }
    print("[Validate] TFLite forward pass OK:", info)
    return info


# ── Validate ONNX model ───────────────────────────────────────────────────────────

def validate_onnx(onnx_path: str = ONNX_MODEL_PATH) -> dict:
    try:
        import onnxruntime as ort
    except ImportError:
        print("[ONNX] onnxruntime not installed — skipping validation.")
        return {}

    sess  = ort.InferenceSession(onnx_path)
    inp   = sess.get_inputs()[0]
    dummy = np.random.rand(1, IMG_HEIGHT, IMG_WIDTH, NUM_CHANNELS).astype(np.float32)
    pred  = sess.run(None, {inp.name: dummy})[0]

    info = {
        "input_name":   inp.name,
        "input_shape":  list(inp.shape),
        "output_shape": list(pred.shape),
        "output_min":   float(pred.min()),
        "output_max":   float(pred.max()),
    }
    print("[Validate] ONNX forward pass OK:", info)
    return info


# ── CLI ───────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--format",    choices=["tflite","onnx","both"],
                   default="both")
    p.add_argument("--quantize",  action="store_true",
                   help="INT8 post-training quantisation for TFLite")
    p.add_argument("--model",     default=KERAS_MODEL_PATH)
    p.add_argument("--tflite_out",default=TFLITE_MODEL_PATH)
    p.add_argument("--onnx_out",  default=ONNX_MODEL_PATH)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.format in ("tflite", "both"):
        if os.path.exists(args.model):
            p = export_tflite(args.model, args.tflite_out, args.quantize)
            if p: validate_tflite(p)
        else:
            print(f"[WARN] Keras model not found at {args.model} — train first.")

    if args.format in ("onnx", "both"):
        if os.path.exists(args.model):
            p = export_onnx(args.model, args.onnx_out)
            if p: validate_onnx(p)
        else:
            print(f"[WARN] Keras model not found at {args.model} — train first.")
