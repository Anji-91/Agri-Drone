# models/losses.py — Segmentation-optimised loss functions

"""
For imbalanced agricultural datasets (most pixels = non-crop),
standard cross-entropy performs poorly.  We provide:
  1. Weighted Categorical Cross-Entropy
  2. Dice Loss (per class)
  3. Focal Loss
  4. Combined Dice + Focal (recommended)
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K


# ── 1. Weighted Categorical Cross-Entropy ────────────────────────────────────────

def weighted_categorical_crossentropy(class_weights=(1.0, 1.5, 2.5)):
    """
    Higher weight on Stressed class (index 2) to handle class imbalance.
    Default weights: Non-Crop=1.0, Healthy=1.5, Stressed=2.5
    """
    weights = tf.constant(class_weights, dtype=tf.float32)

    def loss(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0)
        ce     = -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=-1)  # (B,H,W)
        w      = tf.reduce_sum(y_true * weights, axis=-1)               # (B,H,W)
        return tf.reduce_mean(w * ce)

    loss.__name__ = "weighted_cce"
    return loss


# ── 2. Dice Loss ─────────────────────────────────────────────────────────────────

def dice_coefficient(y_true, y_pred, smooth: float = 1e-6):
    """Per-class Dice averaged over classes."""
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1, 2])  # (B, C)
    union        = tf.reduce_sum(y_true,  axis=[1, 2]) + \
                   tf.reduce_sum(y_pred,  axis=[1, 2])
    dice         = (2.0 * intersection + smooth) / (union + smooth)
    return tf.reduce_mean(dice)


def dice_loss(y_true, y_pred):
    return 1.0 - dice_coefficient(y_true, y_pred)


# ── 3. Focal Loss ─────────────────────────────────────────────────────────────────

def focal_loss(gamma: float = 2.0, alpha: float = 0.25):
    """
    Focal loss down-weights easy examples, focuses on hard (stressed) pixels.
    gamma=2 is standard;  alpha balances positive vs negative classes.
    """
    def loss(y_true, y_pred):
        y_pred  = tf.clip_by_value(y_pred, 1e-7, 1.0)
        ce      = -y_true * tf.math.log(y_pred)
        weight  = alpha * y_true * tf.pow(1.0 - y_pred, gamma)
        fl      = weight * ce
        return tf.reduce_mean(tf.reduce_sum(fl, axis=-1))

    loss.__name__ = "focal_loss"
    return loss


# ── 4. Combined Dice + Focal (recommended) ────────────────────────────────────────

def combined_loss(dice_weight: float = 0.5, focal_weight: float = 0.5,
                  gamma: float = 2.0, alpha: float = 0.25):
    """
    Combines Dice (shape-aware) + Focal (hard-pixel focus).
    Works well for multi-class agricultural segmentation.
    """
    focal = focal_loss(gamma, alpha)

    def loss(y_true, y_pred):
        d = dice_weight  * dice_loss(y_true, y_pred)
        f = focal_weight * focal(y_true, y_pred)
        return d + f

    loss.__name__ = "dice_focal_loss"
    return loss


# ── Metrics ───────────────────────────────────────────────────────────────────────

def mean_iou(num_classes: int = 3):
    """
    Mean Intersection-over-Union across all classes.
    Equivalent to tf.keras.metrics.MeanIoU but works with one-hot targets.
    """
    def metric(y_true, y_pred):
        y_pred_class = tf.argmax(y_pred, axis=-1)
        y_true_class = tf.argmax(y_true, axis=-1)
        iou_scores   = []
        for c in range(num_classes):
            pred_c = tf.cast(tf.equal(y_pred_class, c), tf.float32)
            true_c = tf.cast(tf.equal(y_true_class, c), tf.float32)
            inter  = tf.reduce_sum(pred_c * true_c)
            union  = tf.reduce_sum(pred_c) + tf.reduce_sum(true_c) - inter
            iou_scores.append((inter + 1e-6) / (union + 1e-6))
        return tf.reduce_mean(iou_scores)

    metric.__name__ = "mean_iou"
    return metric


def per_class_accuracy(class_idx: int, class_name: str = ""):
    """Per-class accuracy metric (useful for monitoring stressed-crop recall)."""
    def metric(y_true, y_pred):
        pred  = tf.argmax(y_pred, axis=-1)
        true  = tf.argmax(y_true, axis=-1)
        mask  = tf.equal(true, class_idx)
        corr  = tf.cast(tf.equal(pred, true), tf.float32)
        return tf.reduce_mean(tf.boolean_mask(corr, mask) + 1e-8)

    metric.__name__ = f"acc_{class_name or class_idx}"
    return metric


# ── Quick self-test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    B, H, W, C = 4, 64, 64, 3
    rng    = np.random.default_rng(0)
    y_true = tf.one_hot(rng.integers(0, C, (B, H, W)), C)
    y_pred = tf.nn.softmax(tf.constant(rng.random((B, H, W, C)), dtype=tf.float32))

    print("Weighted CCE :", weighted_categorical_crossentropy()(y_true, y_pred).numpy())
    print("Dice Loss    :", dice_loss(y_true, y_pred).numpy())
    print("Focal Loss   :", focal_loss()(y_true, y_pred).numpy())
    print("Combined Loss:", combined_loss()(y_true, y_pred).numpy())
    print("Mean IoU     :", mean_iou()(y_true, y_pred).numpy())
    print("\nLoss module OK")
