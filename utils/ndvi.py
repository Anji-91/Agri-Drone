# utils/ndvi.py — Vegetation Index Calculations

import numpy as np


def compute_ndvi(nir: np.ndarray, red: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Normalised Difference Vegetation Index.
    NDVI = (NIR - RED) / (NIR + RED)

    Parameters
    ----------
    nir : np.ndarray  — Near-Infrared band  (any float dtype, 0–1 or 0–10000)
    red : np.ndarray  — Red band
    eps : float       — Small epsilon to avoid division by zero

    Returns
    -------
    ndvi : np.ndarray, float32, range [-1, 1]
    """
    nir  = nir.astype(np.float32)
    red  = red.astype(np.float32)
    ndvi = (nir - red) / (nir + red + eps)
    return np.clip(ndvi, -1.0, 1.0)


def compute_ndwi(green: np.ndarray, nir: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Normalised Difference Water Index — detects water bodies and irrigation.
    NDWI = (GREEN - NIR) / (GREEN + NIR)
    """
    green = green.astype(np.float32)
    nir   = nir.astype(np.float32)
    return np.clip((green - nir) / (green + nir + eps), -1.0, 1.0)


def compute_evi(nir: np.ndarray, red: np.ndarray,
                blue: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Enhanced Vegetation Index — less soil / atmosphere noise than NDVI.
    EVI = 2.5 * (NIR - RED) / (NIR + 6*RED - 7.5*BLUE + 1)
    """
    nir, red, blue = (x.astype(np.float32) for x in (nir, red, blue))
    evi = 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1 + eps)
    return np.clip(evi, -1.0, 1.0)


def ndvi_to_label_mask(ndvi: np.ndarray,
                       non_crop_max: float = 0.2,
                       stressed_max: float = 0.45) -> np.ndarray:
    """
    Convert NDVI map to 3-class integer mask used as weak ground-truth.

    Classes
    -------
    0 — Non-Crop  (NDVI < non_crop_max)
    1 — Healthy   (NDVI ≥ stressed_max)
    2 — Stressed  (non_crop_max ≤ NDVI < stressed_max)
    """
    mask = np.zeros(ndvi.shape, dtype=np.uint8)
    mask[ndvi >= non_crop_max]  = 2   # stressed first (default for mid range)
    mask[ndvi >= stressed_max]  = 1   # overwrite with healthy
    # 0 stays where ndvi < non_crop_max  → Non-Crop
    return mask


def build_4channel_input(red: np.ndarray, green: np.ndarray,
                         blue: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """
    Stack R, G, B, NIR into a (H, W, 4) float32 array normalised to [0, 1].
    Accepts both uint16 Sentinel-2 values (0–10000) and uint8 (0–255).
    """
    stack = np.stack([red, green, blue, nir], axis=-1).astype(np.float32)
    max_v = stack.max()
    if max_v > 255:          # Sentinel-2 DN (0-10000)
        max_val = 10000.0
    elif max_v > 1.0:        # uint8 (0-255)
        max_val = 255.0
    else:                    # already float [0,1] - no-op
        max_val = 1.0
    return np.clip(stack / max_val, 0.0, 1.0)


def sentinel2_to_ndvi(image_path: str) -> np.ndarray:
    """
    Load a multi-band GeoTIFF (Sentinel-2) and return its NDVI array.
    Expects band order: [B2(Blue), B3(Green), B4(Red), B8(NIR)] — common export.

    Requires rasterio.  Falls back to a synthetic NDVI if unavailable.
    """
    try:
        import rasterio
        with rasterio.open(image_path) as src:
            # Band indices depend on how the file was exported
            # Adapt these indices for your specific GeoTIFF
            red = src.read(3).astype(np.float32)   # Band 4
            nir = src.read(4).astype(np.float32)   # Band 8
        return compute_ndvi(nir, red)
    except ImportError:
        raise ImportError("Install rasterio:  pip install rasterio")
    except Exception as e:
        raise RuntimeError(f"Could not read {image_path}: {e}")


# ── Quick self-test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    rng  = np.random.default_rng(0)
    nir  = rng.integers(3000, 8000, (256, 256), dtype=np.uint16)
    red  = rng.integers(500,  4000, (256, 256), dtype=np.uint16)
    ndvi = compute_ndvi(nir / 10000, red / 10000)
    mask = ndvi_to_label_mask(ndvi)
    print(f"NDVI range : {ndvi.min():.3f}  ->  {ndvi.max():.3f}")
    unique, counts = np.unique(mask, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  Class {u}: {c} px")
