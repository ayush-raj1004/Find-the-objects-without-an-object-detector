"""Resize, denoise, colour-correct and convert colour spaces."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Prepared:
    bgr: np.ndarray       # resized, white-balanced, denoised
    detail: np.ndarray    # resized only, used for texture (denoising would erase it)
    hsv: np.ndarray
    lab: np.ndarray       # float32, true LAB units (L 0-100)
    scale: float          # working size / original size


def resize_keep_aspect(image, max_side):
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image.copy(), 1.0
    size = (round(width * scale), round(height * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def neutral_white_balance(image, max_gain):
    """Correct a colour cast using only bright, weakly saturated pixels.

    Plain grey-world fails here because a frame full of orange fruit is not
    grey on average. If there is no near-neutral reference, nothing changes.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    neutral = (hsv[..., 1] < 60) & (hsv[..., 2] > 90) & (hsv[..., 2] < 250)
    if neutral.mean() < 0.08:
        return image
    means = image[neutral].mean(axis=0)
    gains = np.clip(means.mean() / np.maximum(means, 1.0), 1 / max_gain, max_gain)
    return np.clip(image.astype(np.float32) * gains, 0, 255).astype(np.uint8)


def preprocess(image, cfg):
    detail, scale = resize_keep_aspect(image, cfg.max_side)
    balanced = neutral_white_balance(detail, cfg.wb_max_gain) if cfg.white_balance else detail
    smooth = cv2.medianBlur(balanced, cfg.median_ksize)
    smooth = cv2.GaussianBlur(smooth, (cfg.gaussian_ksize,) * 2, 0)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(smooth.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    return Prepared(smooth, detail, hsv, lab, scale)
