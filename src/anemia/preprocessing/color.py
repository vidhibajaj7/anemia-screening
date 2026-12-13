from typing import Dict
import cv2
import numpy as np


def apply_shades_of_gray(rgb_img: np.ndarray, p: int = 6, eps: float = 1e-6) -> np.ndarray:
    """
    Shades-of-Gray color constancy algorithm (Minkowski norm p=6).
    Normalizes ambient illumination across different phone cameras and lighting setups.
    When p=1, this reduces to the standard Gray-World assumption.
    """
    img_float = rgb_img.astype(np.float32)
    # Ignore pure black background pixels (from cropped/segmented masks)
    fg_mask = np.any(rgb_img > 5, axis=-1)
    if not np.any(fg_mask):
        return rgb_img

    fg_pixels = img_float[fg_mask]
    norm_vec = np.power(np.mean(np.power(fg_pixels, p), axis=0), 1.0 / p) + eps
    scale = np.mean(norm_vec) / norm_vec

    corrected = np.clip(img_float * scale, 0, 255).astype(np.uint8)
    corrected[~fg_mask] = 0
    return corrected


def extract_handcrafted_color_features(
    rgb_img: np.ndarray, mask: np.ndarray | None = None, normalize_color: bool = True
) -> Dict[str, float]:
    """
    Extracts physiological pallor features from the conjunctiva ROI:
    - Mean & Std in RGB, HSV, and CIELAB spaces.
    - Redness Ratio: R / (R + G + B)
    - Erythema Index: log10(R) - log10(G)
    - CIELAB a* (red-green axis, strongly correlated with hemoglobin concentration).
    """
    if normalize_color:
        rgb_img = apply_shades_of_gray(rgb_img)

    if mask is not None:
        fg = mask > 0
    else:
        # Exclude black padding in pre-cropped images
        fg = np.any(rgb_img > 10, axis=-1)

    if np.sum(fg) < 10:
        fg = np.ones(rgb_img.shape[:2], dtype=bool)

    hsv_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    lab_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)

    r = rgb_img[:, :, 0][fg].astype(np.float32)
    g = rgb_img[:, :, 1][fg].astype(np.float32)
    b = rgb_img[:, :, 2][fg].astype(np.float32)

    h = hsv_img[:, :, 0][fg].astype(np.float32)
    s = hsv_img[:, :, 1][fg].astype(np.float32)
    v = hsv_img[:, :, 2][fg].astype(np.float32)

    l_chan = lab_img[:, :, 0][fg].astype(np.float32)
    a_chan = lab_img[:, :, 1][fg].astype(np.float32) - 128.0  # Center around 0
    b_chan = lab_img[:, :, 2][fg].astype(np.float32) - 128.0

    eps = 1e-5
    rgb_sum = r + g + b + eps
    redness_ratio = r / rgb_sum
    rg_diff = (r - g) / (r + g + eps)
    erythema_idx = np.log10(np.maximum(r, 1.0)) - np.log10(np.maximum(g, 1.0))

    return {
        "r_mean": float(np.mean(r)), "r_std": float(np.std(r)),
        "g_mean": float(np.mean(g)), "g_std": float(np.std(g)),
        "b_mean": float(np.mean(b)), "b_std": float(np.std(b)),
        "h_mean": float(np.mean(h)), "s_mean": float(np.mean(s)), "v_mean": float(np.mean(v)),
        "l_mean": float(np.mean(l_chan)),
        "a_mean": float(np.mean(a_chan)), "a_std": float(np.std(a_chan)),
        "a_p25": float(np.percentile(a_chan, 25)), "a_p75": float(np.percentile(a_chan, 75)),
        "b_lab_mean": float(np.mean(b_chan)),
        "redness_ratio_mean": float(np.mean(redness_ratio)),
        "rg_contrast_mean": float(np.mean(rg_diff)),
        "erythema_idx_mean": float(np.mean(erythema_idx)),
    }
