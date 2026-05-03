# train.py — Full training pipeline for Agri-Drone U-Net

"""
Usage
-----
  python train.py                           # Synthetic data smoke-test
  python train.py --data_dir /path/to/data  # Real image folder
  python train.py --data_dir /data --epochs 100 --batch 16 --lr 0.0001

Dataset folder structure expected:
  data_dir/
    images/    *.png / *.jpg   (RGB or multispectral)
    masks/     *.png           (ground-truth, same filenames)  [optional]
"""

import os, sys, argparse, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (BATCH_SIZE, EPOCHS, LEARNING_RATE, VAL_SPLIT,
                    KERAS_MODEL_PATH, LOG_DIR, RANDOM_SEED,
                    IMG_HEIGHT, IMG_WIDTH, NUM_CHANNELS, NUM_CLASSES)
from models.unet import build_unet, model_summary_stats
from models.losses import combined_loss, mean_iou, per_class_accuracy
from data.preprocessing import make_synthetic_dataset, scan_dataset_folder, make_tf_dataset


# ── CLI ───────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train Agri-Drone U-Net")
    p.add_argument("--data_dir",  type=str,   default=None,
                   help="Root folder with images/ [and masks/] sub-dirs")
    p.add_argument("--epochs",    type=int,   default=EPOCHS)
    p.add_argument("--batch",     type=int,   default=BATCH_SIZE)
    p.add_argument("--lr",        type=float, default=LEARNING_RATE)
    p.add_argument("--synthetic", action="store_true",
                   help="Use synthetic data (debugging / no dataset needed)")
    p.add_argument("--lite",      action="store_true",
                   help="Train the lightweight U-Net-Lite variant")
    p.add_argument("--resume",    type=str,   default=None,
                   help="Path to .keras checkpoint to resume from")
    return p.parse_args()


# ── Callbacks ─────────────────────────────────────────────────────────────────────

def build_callbacks(model_save_path: str, log_dir: str):
    import tensorflow as tf
    os.makedirs(log_dir, exist_ok=True)
    ckpt_dir = os.path.dirname(model_save_path)
    os.makedirs(ckpt_dir, exist_ok=True)

    return [
        # Save best model by validation loss
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_save_path,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),
        # Reduce LR on plateau
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1,
        ),
        # Early stopping
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True,
            verbose=1,
        ),
        # TensorBoard logs
        tf.keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            update_freq="epoch",
        ),
        # CSV logger
        tf.keras.callbacks.CSVLogger(
            os.path.join(log_dir, "training_log.csv"),
            append=True,
        ),
    ]


# ── Dataset builder ───────────────────────────────────────────────────────────────

def build_datasets(args):
    """Return (train_ds, val_ds, test_ds)."""
    if args.synthetic or args.data_dir is None:
        print("[INFO] Using SYNTHETIC dataset for smoke-testing.")
        ds_full = make_synthetic_dataset(n_samples=128, batch_size=args.batch)
        # Simple split: 80/10/10
        n  = 128 // args.batch
        tr = ds_full.take(int(n * 0.8))
        vl = ds_full.skip(int(n * 0.8)).take(int(n * 0.1))
        te = ds_full.skip(int(n * 0.9))
        return tr, vl, te

    img_dir  = os.path.join(args.data_dir, "images")
    mask_dir = os.path.join(args.data_dir, "masks")

    # Fallback to scanning the main dir if 'images' doesn't exist
    if not os.path.isdir(img_dir):
        img_dir = args.data_dir

    img_paths  = scan_dataset_folder(img_dir, "*.png") + \
                 scan_dataset_folder(img_dir, "*.jpg") + \
                 scan_dataset_folder(img_dir, "*.JPG")
                 
    mask_paths = None
    if os.path.isdir(mask_dir):
        mask_paths = [p.replace(img_dir, mask_dir).replace(".jpg", ".png").replace(".JPG", ".png")
                      for p in img_paths]
        mask_paths = [m if os.path.exists(m) else None for m in mask_paths]
        if all(m is None for m in mask_paths):
            mask_paths = None

    np.random.default_rng(RANDOM_SEED).shuffle(img_paths)
    n      = len(img_paths)
    n_val  = int(n * VAL_SPLIT)
    n_test = int(n * 0.1)

    def _split(paths, masks, start, end):
        mp = masks[start:end] if masks else None
        return make_tf_dataset(paths[start:end], mp,
                               args.batch, augment_data=(start==0))

    tr = _split(img_paths, mask_paths, 0,         n - n_val - n_test)
    vl = _split(img_paths, mask_paths, n-n_val-n_test, n-n_test)
    te = _split(img_paths, mask_paths, n-n_test,   n)
    print(f"[INFO] Dataset — train:{n-n_val-n_test}  val:{n_val}  test:{n_test}")
    return tr, vl, te


# ── Main training loop ────────────────────────────────────────────────────────────

def train(args=None):
    import tensorflow as tf
    tf.random.set_seed(RANDOM_SEED)

    if args is None:
        args = parse_args()

    # ── Build or load model ───────────────────────────────────────────────────
    if args.resume and os.path.exists(args.resume):
        print(f"[INFO] Resuming from checkpoint: {args.resume}")
        model = tf.keras.models.load_model(
            args.resume,
            custom_objects={
                "dice_focal_loss": combined_loss(),
                "mean_iou":        mean_iou(),
            },
        )
    else:
        from models.unet import build_unet_lite
        model = build_unet_lite() if args.lite else build_unet()

    stats = model_summary_stats(model)
    print(f"\n[INFO] Model: {model.name}")
    print(f"       Total params : {stats['total_params']:,}")
    print(f"       Size (est.)  : {stats['size_mb_approx']:.1f} MB\n")

    # ── Compile ───────────────────────────────────────────────────────────────
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.lr,
                                         clipnorm=1.0)
    model.compile(
        optimizer=optimizer,
        loss=combined_loss(dice_weight=0.5, focal_weight=0.5),
        metrics=[
            mean_iou(NUM_CLASSES),
            per_class_accuracy(0, "non_crop"),
            per_class_accuracy(1, "healthy"),
            per_class_accuracy(2, "stressed"),
        ],
    )

    # ── Datasets ──────────────────────────────────────────────────────────────
    train_ds, val_ds, test_ds = build_datasets(args)

    # ── Callbacks ─────────────────────────────────────────────────────────────
    run_id    = time.strftime("%Y%m%d_%H%M%S")
    log_dir   = os.path.join(LOG_DIR, run_id)
    callbacks = build_callbacks(KERAS_MODEL_PATH, log_dir)

    # ── Fit (Explicit GPU) ───────────────────────────────────────────────────
    print(f"[INFO] Training for up to {args.epochs} epochs ...\n")
    print("[INFO] Attempting to enforce GPU execution...")
    try:
        with tf.device('/GPU:0'):
            history = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=args.epochs,
                callbacks=callbacks,
                verbose=1,
            )
    except RuntimeError as e:
        print(f"[WARNING] GPU not available or failed to bind: {e}")
        print("[INFO] Falling back to default device (CPU/RAM)...")
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs,
            callbacks=callbacks,
            verbose=1,
        )

    # ── Evaluate on test set ─────────────────────────────────────────────────
    print("\n[INFO] Evaluating on test set ...")
    test_results = model.evaluate(test_ds, verbose=1)
    metric_names = ["loss"] + [m.name for m in model.metrics]
    test_metrics = dict(zip(metric_names, test_results))

    # ── Save training history ─────────────────────────────────────────────────
    history_path = os.path.join(log_dir, "history.json")
    with open(history_path, "w") as f:
        json.dump({k: [float(v) for v in vs]
                   for k, vs in history.history.items()}, f, indent=2)

    result_path = os.path.join(log_dir, "test_results.json")
    with open(result_path, "w") as f:
        json.dump(test_metrics, f, indent=2)

    print(f"\n[INFO] Best model saved -> {KERAS_MODEL_PATH}")
    print(f"[INFO] Logs           -> {log_dir}")
    print("\n-- Test Results ------------------------------------------")
    for k, v in test_metrics.items():
        print(f"  {k:35s}: {v:.4f}")

    return model, history, test_metrics


if __name__ == "__main__":
    train()
