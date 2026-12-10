"""Shape, colour and texture descriptors for each candidate region."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Candidate:
    mask: np.ndarray
    contour: np.ndarray
    bbox: tuple            # x, y, w, h
    centre: tuple          # x, y (centroid of visible pixels)
    area: float
    perimeter: float
    aspect_ratio: float
    circularity: float
    solidity: float
    ellipse_fill: float
    hu_moments: list
    median_hue: float
    hue_saturation_hist: np.ndarray
    texture: float


def peel_texture(gray, hsv, mask):
    """Median high-frequency amplitude inside the fruit (pitted peel is higher).

    The rim is eroded and highlights are excluded. This cue depends on focus
    and resolution, so it has a small weight.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    inner = cv2.erode(mask, kernel) > 0
    inner &= ~((hsv[..., 1] < 70) & (hsv[..., 2] > 180))
    if inner.sum() < 50:
        return None
    residual = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 2.0))
    return float(np.median(residual[inner]))


def extract_features(instance, prepared, gray):
    """Return a Candidate, or None for a degenerate region. Works on a crop."""
    full = instance.astype(np.uint8) * 255
    x, y, w, h = cv2.boundingRect(full)
    if w < 5 or h < 5:
        return None
    pad = 12
    x0, y0 = max(0, x - pad), max(0, y - pad)
    window = (slice(y0, y + h + pad), slice(x0, x + w + pad))
    crop = full[window]
    contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    local = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(local)
    perimeter = cv2.arcLength(local, True)
    if area <= 0 or perimeter <= 0:
        return None
    hull_area = cv2.contourArea(cv2.convexHull(local))
    contour = local + np.array([x0, y0])
    bx, by, bw, bh = cv2.boundingRect(contour)
    moments = cv2.moments(contour)
    ellipse_fill, aspect = 0.0, bw / bh
    if len(contour) >= 5:
        _, (axis_a, axis_b), _ = cv2.fitEllipse(contour)
        if min(axis_a, axis_b) > 0:
            ellipse_fill = min(1.0, area / (np.pi * axis_a * axis_b / 4))
            aspect = max(axis_a, axis_b) / min(axis_a, axis_b)

    hsv = prepared.hsv[window]
    coloured = (crop > 0) & (hsv[..., 1] > 70) & (hsv[..., 2] > 40)
    if not coloured.any():
        coloured = crop > 0
    # circular median: hue wraps at 180, so unwrap red before taking the median
    hues = hsv[..., 0][coloured].astype(np.float32)
    median_hue = float(np.median(np.where(hues > 140, hues - 180, hues)))
    hist = cv2.calcHist([hsv], [0, 1], coloured.astype(np.uint8), [36, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 1.0, 0, cv2.NORM_L1)
    hu = cv2.HuMoments(cv2.moments(local)).ravel()
    return Candidate(
        mask=instance, contour=contour, bbox=(bx, by, bw, bh),
        centre=(moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]),
        area=area, perimeter=perimeter, aspect_ratio=aspect,
        circularity=min(1.0, 4 * np.pi * area / perimeter ** 2),
        solidity=area / hull_area if hull_area else 0.0,
        ellipse_fill=ellipse_fill,
        hu_moments=[float(-np.sign(v) * np.log10(abs(v) + 1e-30)) for v in hu],
        median_hue=median_hue, hue_saturation_hist=hist,
        texture=peel_texture(gray[window], hsv, crop))


def passes_filters(candidate, image_area, cfg):
    return (cfg.min_area_fraction * image_area <= candidate.area <= cfg.max_area_fraction * image_area
            and candidate.solidity >= cfg.min_solidity
            and candidate.circularity >= cfg.min_circularity
            and candidate.aspect_ratio <= cfg.max_aspect_ratio)
