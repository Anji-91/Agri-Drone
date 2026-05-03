# utils/visualization.py — Coloured overlays, segmentation maps, flight-path plots

import numpy as np
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CLASS_COLORS, CLASS_LABELS, OUTPUT_DIR


# ── Colour map ────────────────────────────────────────────────────────────────────

def mask_to_rgb(mask: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """
    Convert (H, W) integer mask → (H, W, 3) uint8 RGB image.
    Uses CLASS_COLORS mapping from config.
    """
    H, W    = mask.shape
    rgb_out = np.zeros((H, W, 3), dtype=np.uint8)
    for cls_id, color in CLASS_COLORS.items():
        rgb_out[mask == cls_id] = color
    return rgb_out


def overlay_mask_on_image(image_rgb: np.ndarray,
                           mask: np.ndarray,
                           alpha: float = 0.45) -> np.ndarray:
    """
    Blend the colour segmentation mask over the original RGB image.

    Parameters
    ----------
    image_rgb : (H, W, 3) float32 [0,1] or uint8 [0,255]
    mask      : (H, W) int array
    alpha     : blending factor for the mask (0=original, 1=full mask)

    Returns
    -------
    blended   : (H, W, 3) uint8
    """
    if image_rgb.dtype != np.uint8:
        image_rgb = (np.clip(image_rgb, 0, 1) * 255).astype(np.uint8)
    mask_rgb = mask_to_rgb(mask)
    blended  = (image_rgb.astype(float) * (1 - alpha) +
                mask_rgb.astype(float)  * alpha).clip(0, 255).astype(np.uint8)
    return blended


def draw_legend(img: np.ndarray) -> np.ndarray:
    """
    Add a colour legend bar to the bottom of an image (pure-numpy, no PIL needed).
    Falls back gracefully if PIL is unavailable.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
        pil_img = Image.fromarray(img)
        draw    = ImageDraw.Draw(pil_img)
        H, W    = img.shape[:2]
        bar_h   = max(30, H // 15)
        legend  = Image.new("RGB", (W, bar_h), (30, 30, 30))
        ld      = ImageDraw.Draw(legend)
        box_w   = W // len(CLASS_COLORS)
        for i, (cls_id, color) in enumerate(CLASS_COLORS.items()):
            ld.rectangle([i*box_w, 0, (i+1)*box_w, bar_h], fill=color)
            ld.text((i*box_w + 6, 6), CLASS_LABELS[cls_id], fill=(255,255,255))
        combo = Image.new("RGB", (W, H + bar_h))
        combo.paste(pil_img, (0, 0))
        combo.paste(legend,  (0, H))
        return np.array(combo)
    except Exception:
        return img          # Return unchanged if PIL not available


# ── Flight-path visualisation ─────────────────────────────────────────────────────

def draw_flight_path(segmentation_rgb: np.ndarray,
                     flight_plan,
                     save_path: str = None) -> np.ndarray:
    """
    Draw the drone waypoints and path arrows on the segmentation map.

    Parameters
    ----------
    segmentation_rgb : (H, W, 3) uint8 — output of overlay_mask_on_image()
    flight_plan      : FlightPlan dataclass from path_planning.py
    save_path        : optional path to save the image

    Returns
    -------
    annotated : (H, W, 3) uint8
    """
    try:
        import cv2
    except ImportError:
        print("OpenCV not found — skipping path visualisation")
        return segmentation_rgb

    vis = segmentation_rgb.copy()
    wps = flight_plan.waypoints
    if not wps:
        return vis

    # Draw waypoint lines
    for i in range(1, len(wps)):
        pt1 = (int(wps[i-1].col_px), int(wps[i-1].row_px))
        pt2 = (int(wps[i].col_px),   int(wps[i].row_px))
        color = (255, 165, 0) if wps[i].action == "spray" else (200, 200, 255)
        cv2.line(vis, pt1, pt2, color, 1)

    # Draw waypoint circles
    for wp in wps:
        pt     = (int(wp.col_px), int(wp.row_px))
        colour = (0, 255, 255) if wp.action == "spray" else (150, 150, 255)
        cv2.circle(vis, pt, 3, colour, -1)

    # Mark start / end
    if wps:
        cv2.circle(vis, (int(wps[0].col_px),  int(wps[0].row_px)),  6, (0,255,0), 2)
        cv2.circle(vis, (int(wps[-1].col_px), int(wps[-1].row_px)), 6, (0,0,255), 2)

    if save_path:
        cv2.imwrite(save_path, vis[:, :, ::-1])   # RGB → BGR for OpenCV

    return vis


# ── Matplotlib dashboard ─────────────────────────────────────────────────────────

def plot_prediction_dashboard(image: np.ndarray,
                               mask_true: np.ndarray,
                               mask_pred: np.ndarray,
                               ndvi: np.ndarray = None,
                               flight_plan=None,
                               save_path: str = None):
    """
    Multi-panel matplotlib figure:
      [0] Input RGB  [1] NDVI  [2] Ground-truth mask  [3] Predicted mask
      [4] Overlay    [5] Flight path (if supplied)
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.colors import ListedColormap

    n_panels = 5 + (1 if flight_plan else 0)
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))
    fig.patch.set_facecolor("#1a1a2e")

    cmap_seg = ListedColormap([
        np.array(CLASS_COLORS[0]) / 255,
        np.array(CLASS_COLORS[1]) / 255,
        np.array(CLASS_COLORS[2]) / 255,
    ])

    def _imshow(ax, img, title, cmap=None, vmin=None, vmax=None):
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, color="white", fontsize=10, pad=5)
        ax.axis("off")
        ax.set_facecolor("#0a0a23")

    # Panel 0 — RGB
    rgb = image[..., :3]
    if rgb.max() <= 1:
        rgb = (rgb * 255).astype(np.uint8)
    _imshow(axes[0], rgb, "Input (RGB)")

    # Panel 1 — NDVI
    if ndvi is not None:
        _imshow(axes[1], ndvi, "NDVI", cmap="RdYlGn", vmin=-1, vmax=1)
        fig.colorbar(plt.cm.ScalarMappable(cmap="RdYlGn",
                     norm=plt.Normalize(-1,1)), ax=axes[1], fraction=0.046)
    else:
        axes[1].set_visible(False)

    # Panel 2 — Ground-truth
    _imshow(axes[2], mask_true, "Ground-truth Mask", cmap=cmap_seg, vmin=0, vmax=2)

    # Panel 3 — Prediction
    _imshow(axes[3], mask_pred, "Predicted Mask", cmap=cmap_seg, vmin=0, vmax=2)

    # Panel 4 — Overlay
    overlay = overlay_mask_on_image(rgb, mask_pred)
    _imshow(axes[4], overlay, "Overlay (Pred)")

    # Panel 5 — Flight path
    if flight_plan and len(axes) > 5:
        path_vis = draw_flight_path(overlay.copy(), flight_plan)
        _imshow(axes[5], path_vis, f"Flight Path  ({len(flight_plan.zones)} zones)")

    # Legend
    patches = [mpatches.Patch(color=np.array(c)/255, label=lbl)
               for (_, c), (_, lbl) in zip(CLASS_COLORS.items(), CLASS_LABELS.items())]
    fig.legend(handles=patches, loc="lower center", ncol=3,
               facecolor="#1a1a2e", labelcolor="white", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"Dashboard saved -> {save_path}")
    return fig


# ── Save segmentation PNG ─────────────────────────────────────────────────────────

def save_segmentation_png(mask: np.ndarray, save_path: str,
                           with_legend: bool = True):
    """Save coloured mask to PNG."""
    from PIL import Image
    rgb = mask_to_rgb(mask)
    if with_legend:
        rgb = draw_legend(rgb)
    Image.fromarray(rgb).save(save_path)
    print(f"Segmentation PNG -> {save_path}")


# ── Compute per-class metrics ─────────────────────────────────────────────────────

def compute_segmentation_metrics(mask_true: np.ndarray,
                                  mask_pred: np.ndarray,
                                  num_classes: int = 3) -> dict:
    """
    Pixel-level accuracy, per-class IoU, mean IoU.

    Returns
    -------
    dict with: pixel_accuracy, mean_iou, per_class_iou, per_class_precision,
               per_class_recall, per_class_f1
    """
    flat_t = mask_true.ravel()
    flat_p = mask_pred.ravel()

    total_correct = (flat_t == flat_p).sum()
    pixel_acc     = total_correct / flat_t.size

    per_iou, per_prec, per_rec, per_f1 = [], [], [], []
    for c in range(num_classes):
        tp = ((flat_p == c) & (flat_t == c)).sum()
        fp = ((flat_p == c) & (flat_t != c)).sum()
        fn = ((flat_p != c) & (flat_t == c)).sum()
        iou  = tp / max(tp + fp + fn, 1)
        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-8)
        per_iou.append(round(float(iou),  4))
        per_prec.append(round(float(prec), 4))
        per_rec.append(round(float(rec),  4))
        per_f1.append(round(float(f1),   4))

    return {
        "pixel_accuracy":     round(float(pixel_acc), 4),
        "mean_iou":           round(float(np.mean(per_iou)), 4),
        "per_class_iou":      dict(zip(CLASS_LABELS.values(), per_iou)),
        "per_class_precision":dict(zip(CLASS_LABELS.values(), per_prec)),
        "per_class_recall":   dict(zip(CLASS_LABELS.values(), per_rec)),
        "per_class_f1":       dict(zip(CLASS_LABELS.values(), per_f1)),
    }


if __name__ == "__main__":
    rng   = np.random.default_rng(0)
    image = rng.random((256, 256, 4)).astype(np.float32)
    mask  = rng.integers(0, 3, (256, 256), dtype=np.uint8)
    rgb   = overlay_mask_on_image(image[..., :3], mask)
    print("Overlay shape:", rgb.shape, rgb.dtype)
    metrics = compute_segmentation_metrics(mask, mask)  # perfect
    print("Self-metrics (perfect):", metrics)
