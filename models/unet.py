# models/unet.py — Attention U-Net for crop health segmentation

"""
Architecture: Attention U-Net
  • Encoder: 4 stages of Conv→BN→ReLU×2 + MaxPool
  • Bottleneck: Conv×2 with Dropout
  • Decoder: UpSampling + Attention Gate + Skip Connection + Conv×2
  • Output: 1×1 Conv + Softmax (3 classes)

Reference: Oktay et al. (2018) "Attention U-Net"
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (IMG_HEIGHT, IMG_WIDTH, NUM_CHANNELS, NUM_CLASSES,
                    UNET_FILTERS, DROPOUT_RATE, USE_BATCH_NORM)


# ── Building blocks ─────────────────────────────────────────────────────────────

def conv_block(x, filters: int, name_prefix: str, use_bn: bool = USE_BATCH_NORM):
    """Two consecutive Conv2D → (BN) → ReLU."""
    from tensorflow.keras import layers
    x = layers.Conv2D(filters, 3, padding="same",
                      kernel_initializer="he_normal",
                      name=f"{name_prefix}_conv1")(x)
    if use_bn:
        x = layers.BatchNormalization(name=f"{name_prefix}_bn1")(x)
    x = layers.Activation("relu", name=f"{name_prefix}_relu1")(x)

    x = layers.Conv2D(filters, 3, padding="same",
                      kernel_initializer="he_normal",
                      name=f"{name_prefix}_conv2")(x)
    if use_bn:
        x = layers.BatchNormalization(name=f"{name_prefix}_bn2")(x)
    x = layers.Activation("relu", name=f"{name_prefix}_relu2")(x)
    return x


def encoder_block(x, filters: int, name_prefix: str):
    """Conv block + MaxPool → returns (skip_tensor, pooled_tensor)."""
    from tensorflow.keras import layers
    skip = conv_block(x, filters, name_prefix)
    pool = layers.MaxPooling2D((2, 2), name=f"{name_prefix}_pool")(skip)
    return skip, pool


def attention_gate(g, s, filters: int, name_prefix: str):
    """
    Attention Gate between gating signal g (from decoder) and
    skip connection s (from encoder).

    Produces a soft attention map that highlights relevant spatial regions.
    """
    from tensorflow.keras import layers
    Wg = layers.Conv2D(filters, 1, padding="same",
                       name=f"{name_prefix}_Wg")(g)
    Ws = layers.Conv2D(filters, 1, padding="same",
                       name=f"{name_prefix}_Ws")(s)
    psi = layers.Activation("relu",
          name=f"{name_prefix}_relu")(layers.Add(
          name=f"{name_prefix}_add")([Wg, Ws]))
    psi = layers.Conv2D(1, 1, padding="same",
                        name=f"{name_prefix}_psi")(psi)
    psi = layers.Activation("sigmoid",
                             name=f"{name_prefix}_sig")(psi)
    return layers.Multiply(name=f"{name_prefix}_out")([s, psi])


def decoder_block(x, skip, filters: int, name_prefix: str,
                  use_attention: bool = True):
    """UpSampling2D → (AttentionGate) → Concatenate skip → ConvBlock."""
    from tensorflow.keras import layers
    x = layers.UpSampling2D((2, 2), interpolation="bilinear",
                             name=f"{name_prefix}_up")(x)
    if use_attention:
        skip = attention_gate(x, skip, filters // 2, name_prefix + "_attn")
    x = layers.Concatenate(name=f"{name_prefix}_cat")([x, skip])
    x = conv_block(x, filters, name_prefix)
    return x


# ── Full model ──────────────────────────────────────────────────────────────────

def build_unet(input_height: int  = IMG_HEIGHT,
               input_width:  int  = IMG_WIDTH,
               n_channels:   int  = NUM_CHANNELS,
               n_classes:    int  = NUM_CLASSES,
               filters:      list = None,
               dropout_rate: float = DROPOUT_RATE,
               use_attention: bool = True):
    """
    Build and return the Attention U-Net model.

    Parameters
    ----------
    input_height, input_width : int  — Spatial dimensions of input patches
    n_channels  : int               — Number of input bands (4 = RGBN)
    n_classes   : int               — Number of output classes
    filters     : list[int]         — Filters per encoder stage
    dropout_rate: float             — Dropout in bottleneck
    use_attention: bool             — Toggle attention gates

    Returns
    -------
    model : tf.keras.Model
    """
    import tensorflow as tf
    from tensorflow.keras import layers, Model

    if filters is None:
        filters = UNET_FILTERS

    inputs = layers.Input(shape=(input_height, input_width, n_channels),
                          name="input_image")

    # ── Encoder ──────────────────────────────────────────────────────────────
    s1, p1 = encoder_block(inputs, filters[0], "enc1")
    s2, p2 = encoder_block(p1,     filters[1], "enc2")
    s3, p3 = encoder_block(p2,     filters[2], "enc3")
    s4, p4 = encoder_block(p3,     filters[3], "enc4")

    # ── Bottleneck ────────────────────────────────────────────────────────────
    b = conv_block(p4, filters[3] * 2, "bottleneck")
    b = layers.Dropout(dropout_rate, name="bottleneck_drop")(b)

    # ── Decoder ───────────────────────────────────────────────────────────────
    d4 = decoder_block(b,  s4, filters[3], "dec4", use_attention)
    d3 = decoder_block(d4, s3, filters[2], "dec3", use_attention)
    d2 = decoder_block(d3, s2, filters[1], "dec2", use_attention)
    d1 = decoder_block(d2, s1, filters[0], "dec1", use_attention)

    # ── Output head ───────────────────────────────────────────────────────────
    outputs = layers.Conv2D(n_classes, 1, padding="same",
                            name="output_conv")(d1)
    outputs = layers.Activation("softmax", name="output_softmax")(outputs)

    model = Model(inputs=inputs, outputs=outputs, name="Attention_UNet_AgriDrone")
    return model


# ── Lightweight variant for edge deployment ──────────────────────────────────────

def build_unet_lite(input_height: int  = IMG_HEIGHT,
                    input_width:  int  = IMG_WIDTH,
                    n_channels:   int  = NUM_CHANNELS,
                    n_classes:    int  = NUM_CLASSES):
    """
    Smaller U-Net for TFLite / ONNX deployment on drone hardware.
    Uses half the filters and no attention gates.
    """
    lite_filters = [32, 64, 128, 256]
    return build_unet(input_height, input_width, n_channels, n_classes,
                      filters=lite_filters, dropout_rate=0.2,
                      use_attention=False)


# ── Parameter count helper ────────────────────────────────────────────────────────

def model_summary_stats(model) -> dict:
    total   = model.count_params()
    train   = sum(w.numpy().size for w in model.trainable_weights)
    nontrain = total - train
    return {
        "total_params":       total,
        "trainable_params":   train,
        "non_trainable_params": nontrain,
        "size_mb_approx":     total * 4 / 1e6,  # float32
    }


# ── Quick build test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import numpy as np
    model = build_unet()
    model.summary(line_length=90)
    stats = model_summary_stats(model)
    print("\n-- Model Stats ----------------------------------")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # Forward pass smoke-test
    dummy = np.random.rand(2, IMG_HEIGHT, IMG_WIDTH, NUM_CHANNELS).astype(np.float32)
    out   = model.predict(dummy, verbose=0)
    print(f"\n  Input  shape: {dummy.shape}")
    print(f"  Output shape: {out.shape}")
    print(f"  Output sums (should be ~1.0): {out[0].sum(axis=-1).mean():.4f}")
    print("\nU-Net build OK")
