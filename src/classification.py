"""Weighted similarity scoring, in-image matching and duplicate removal."""
from dataclasses import dataclass

import cv2
import numpy as np

from feature_extraction import Candidate


@dataclass
class Detection:
    candidate: Candidate
    label: str            # Apple, Orange or Unknown
    confidence: float     # similarity score 0..1, NOT a calibrated probability
    scores: dict
    object_id: str = ""


def _hue_similarity(hue, centre_tolerance):
    centre, tolerance = centre_tolerance
    return float(np.exp(-0.5 * ((hue - centre) / tolerance) ** 2))


def _ramp(value, low, high):
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def score_candidate(c, cfg):
    colour = {
        "Apple": max(_hue_similarity(c.median_hue, cfg.apple_red_hue),
                     _hue_similarity(c.median_hue, cfg.apple_green_hue)),
        "Orange": _hue_similarity(c.median_hue, cfg.orange_hue),
    }
    if c.texture is None:
        pitted = 0.5
    else:
        pitted = 1 / (1 + np.exp(-(c.texture - cfg.texture_pivot) / cfg.texture_scale))
    texture = {"Apple": 1 - pitted, "Orange": pitted}
    # shape says "is this one round-ish fruit", it barely separates the classes
    shape = (_ramp(c.solidity, 0.65, 0.95) + _ramp(c.ellipse_fill, 0.65, 0.95)
             + (1 - _ramp(c.aspect_ratio, 1.25, 2.2))) / 3
    w = cfg.weights
    return {label: w["colour"] * colour[label] + w["texture"] * float(texture[label])
            + w["shape"] * shape for label in colour}


def _decide(scores, cfg):
    label = max(scores, key=scores.get)
    ordered = sorted(scores.values(), reverse=True)
    if ordered[0] < cfg.min_confidence or ordered[0] - ordered[1] < cfg.min_margin:
        return "Unknown", ordered[0]
    return label, ordered[0]


def _histogram_similarity(a, b):
    return 1.0 - cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)


def classify(candidates, cfg):
    """Two passes: fixed colour/texture priors, then matching against the most
    confident instances found in the same image (same light, same camera)."""
    all_scores = [score_candidate(c, cfg) for c in candidates]
    first = [_decide(s, cfg) for s in all_scores]
    anchors = {}
    for label in ("Apple", "Orange"):
        anchors[label] = [i for i, (name, conf) in enumerate(first)
                          if name == label and conf >= cfg.anchor_confidence]

    detections = []
    for i, (candidate, scores) in enumerate(zip(candidates, all_scores)):
        final = dict(scores)
        matches = {}
        for label, members in anchors.items():
            others = [j for j in members if j != i]
            if others:
                matches[label] = max(_histogram_similarity(
                    candidate.hue_saturation_hist, candidates[j].hue_saturation_hist) for j in others)
        if cfg.use_in_image_matching and len(matches) == 2:
            for label in final:
                final[label] = ((1 - cfg.matching_weight) * final[label]
                                + cfg.matching_weight * matches[label])
        label, confidence = _decide(final, cfg)
        detections.append(Detection(candidate, label, float(confidence), final))
    return detections


def _overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    inter = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    union = aw * ah + bw * bh - inter
    return inter / union, inter / min(aw * ah, bw * bh)


def remove_duplicates(detections, cfg):
    """Greedy suppression. Containment only counts when pixel masks overlap too,
    so a small fruit in front of a big one is not deleted by its box alone."""
    kept = []
    for det in sorted(detections, key=lambda d: (d.candidate.area, d.confidence), reverse=True):
        duplicate = False
        for other in kept:
            iou, contained = _overlap(det.candidate.bbox, other.candidate.bbox)
            shared = (det.candidate.mask & other.candidate.mask).sum() / max(1, det.candidate.mask.sum())
            if iou > cfg.duplicate_iou or (contained > cfg.duplicate_containment and shared > 0.5):
                duplicate = True
                break
        if not duplicate:
            kept.append(det)
    return kept


def assign_ids(detections):
    """IDs run top-to-bottom, left-to-right, per class."""
    ordered = sorted(detections, key=lambda d: (round(d.candidate.centre[1] / 80),
                                                d.candidate.centre[0]))
    counts = {}
    for det in ordered:
        counts[det.label] = counts.get(det.label, 0) + 1
        det.object_id = f"{det.label}_{counts[det.label]}"
    return ordered
