from dataclasses import dataclass
from typing import List
import cv2
import numpy as np


@dataclass
class QualityReport:
    passed: bool
    blur_score: float
    mean_brightness: float
    glare_ratio: float
    reasons: List[str]


def check_image_quality(
    rgb_image: np.ndarray,
    min_laplacian_var: float = 50.0,
    min_brightness: float = 40.0,
    max_brightness: float = 230.0,
    max_glare_ratio: float = 0.08,
) -> QualityReport:
    """
    Evaluates an RGB image for common phone-capture failures:
    1. Motion/focus blur (Variance of Laplacian).
    2. Under/over-exposure (Mean luminance).
    3. Specular flash glare on the wet conjunctiva (fraction of near-white pixels).
    """
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)

    # 1. Blur check (only on non-zero pixels if image is pre-masked)
    valid_mask = gray > 5

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    mean_brightness = float(gray[valid_mask].mean()) if np.any(valid_mask) else 0.0

    # 2. Glare check (pixels saturated > 245 across all channels inside valid region)
    total_valid = max(int(np.sum(valid_mask)), 1)
    glare_pixels = np.sum((gray > 245) & valid_mask)
    glare_ratio = float(glare_pixels / total_valid)

    reasons = []
    if blur_score < min_laplacian_var:
        reasons.append(f"Image is too blurry (score {blur_score:.1f} < {min_laplacian_var}). Hold phone steady.")
    if mean_brightness < min_brightness:
        reasons.append(f"Lighting is too dark ({mean_brightness:.1f}). Move to bright, indirect light.")
    elif mean_brightness > max_brightness:
        reasons.append(f"Image is overexposed ({mean_brightness:.1f}). Avoid direct flash.")
    if glare_ratio > max_glare_ratio:
        reasons.append(f"Too much glare on the eyelid ({glare_ratio*100:.1f}%). Tilt slightly to reduce reflection.")

    return QualityReport(
        passed=len(reasons) == 0,
        blur_score=blur_score,
        mean_brightness=mean_brightness,
        glare_ratio=glare_ratio,
        reasons=reasons,
    )
