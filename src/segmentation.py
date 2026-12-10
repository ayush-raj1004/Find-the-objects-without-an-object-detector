"""Foreground mask, then marker-controlled watershed to separate instances."""
import cv2
import numpy as np


def _kernel(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def colour_mask(hsv, ranges):
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for low, high in ranges.values():
        mask |= cv2.inRange(hsv, np.array(low), np.array(high))
    return mask


def background_mask(lab, cfg):
    """255 where a pixel differs from the dominant colours along the border."""
    height, width = lab.shape[:2]
    band = max(2, int(min(height, width) * cfg.border_fraction))
    border = np.concatenate([
        lab[:band].reshape(-1, 3), lab[-band:].reshape(-1, 3),
        lab[:, :band].reshape(-1, 3), lab[:, -band:].reshape(-1, 3)])
    weights = np.array([cfg.lightness_weight, 1.0, 1.0], np.float32)
    samples = (border * weights).astype(np.float32)
    cv2.setRNGSeed(0)  # repeatable results
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, centres = cv2.kmeans(samples, cfg.background_clusters, None,
                                    criteria, 3, cv2.KMEANS_PP_CENTERS)
    shares = np.bincount(labels.ravel(), minlength=cfg.background_clusters) / len(labels)
    distance = np.full((height, width), np.inf, np.float32)
    weighted = lab * weights
    for centre, share in zip(centres, shares):
        if share >= cfg.background_min_share:
            distance = np.minimum(distance, np.linalg.norm(weighted - centre, axis=2))
    return (distance > cfg.background_distance).astype(np.uint8) * 255


def fill_small_holes(mask, max_area):
    """Fill highlights and stem gaps without filling real gaps between fruit."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(mask), 4)
    filled = mask.copy()
    height, width = mask.shape
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        inside = x > 0 and y > 0 and x + w < width and y + h < height
        if inside and area <= max_area:
            filled[labels == i] = 255
    return filled


def foreground_mask(prepared, cfg):
    mask = colour_mask(prepared.hsv, cfg.hsv_ranges)
    if cfg.use_background_model:
        mask &= background_mask(prepared.lab, cfg)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(cfg.open_ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel(cfg.close_ksize))
    return fill_small_holes(mask, cfg.max_hole_fraction * mask.size)


def split_by_colour(mask, hsv, cfg):
    """Split a blob into red / orange / green parts only if two parts are large.

    This separates a red apple overlapping an orange, where the outline alone
    has no neck. Mottled single-colour fruit stays whole.
    """
    count, blobs = cv2.connectedComponents(mask)
    # Rotate hue by 30 BEFORE filtering: red wraps around 0/179, and a median of
    # mixed 0s and 179s would otherwise come out as green.
    rotated = ((hsv[..., 0].astype(np.int16) + 30) % 180).astype(np.uint8)
    hue = cv2.medianBlur(rotated, 9)
    groups = [hue < 39, (hue >= 39) & (hue < 60), (hue >= 60) & (hue < 130)]
    parts = []
    min_area = cfg.min_area_fraction * mask.size
    for i in range(1, count):
        blob = blobs == i
        area = blob.sum()
        if area < min_area:
            continue
        # Compare each colour piece with ONE fruit, not with the whole cluster:
        # in a row of five, a single apple is under 20% of the blob.
        depth = cv2.distanceTransform(np.pad(blob, 1).astype(np.uint8), cv2.DIST_L2, 3).max()
        one_fruit = min(area, np.pi * depth ** 2)
        pieces = []
        for group in groups:
            piece = (blob & group).astype(np.uint8) * 255
            piece = cv2.morphologyEx(piece, cv2.MORPH_OPEN, _kernel(9))
            n, labels, stats, _ = cv2.connectedComponentsWithStats(piece)
            for j in range(1, n):
                if stats[j, cv2.CC_STAT_AREA] >= max(min_area, cfg.colour_split_min_share * one_fruit):
                    pieces.append(labels == j)
        if len(pieces) < 2:
            parts.append(blob)
            continue
        # give left-over pixels to the nearest accepted piece
        distances = [cv2.distanceTransform((~p).astype(np.uint8), cv2.DIST_L2, 3) for p in pieces]
        nearest = np.argmin(np.stack(distances), axis=0)
        parts.extend(blob & (nearest == k) for k in range(len(pieces)))
    return parts


def find_seeds(distance, radius, cfg):
    """Distance-transform maxima, merging maxima that share one dome."""
    window = max(3, int(radius * cfg.peak_window_fraction) | 1)
    x0, y0, w, h = cv2.boundingRect((distance > 0).astype(np.uint8))
    peaks = np.zeros(distance.shape, bool)
    crop = distance[y0:y0 + h, x0:x0 + w]  # dilate the blob only, not the frame
    peaks[y0:y0 + h, x0:x0 + w] = crop >= cv2.dilate(crop, _kernel(window)) - 1e-3
    peaks &= distance >= radius * cfg.min_peak_fraction
    count, _, _, centroids = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
    points = []
    for x, y in centroids[1:count]:
        x, y = int(round(x)), int(round(y))
        points.append((float(distance[y, x]), x, y))
    kept = []
    for value, x, y in sorted(points, reverse=True):
        duplicate = False
        for other_value, ox, oy in kept:
            steps = int(max(abs(ox - x), abs(oy - y))) + 1
            line = distance[np.linspace(y, oy, steps).astype(int),
                            np.linspace(x, ox, steps).astype(int)]
            if line.min() >= cfg.same_object_saddle * min(value, other_value):
                duplicate = True
                break
        if not duplicate:
            kept.append((value, x, y))
    return kept


def separate_instances(mask, prepared, cfg):
    """Return (list of boolean instance masks, seed points)."""
    parts = split_by_colour(mask, prepared.hsv, cfg) if cfg.colour_split else None
    if parts is None:
        count, labels = cv2.connectedComponents(mask)
        parts = [labels == i for i in range(1, count)]
    if not parts:
        return [], []
    distances = [cv2.distanceTransform(
        cv2.copyMakeBorder(p.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT),
        cv2.DIST_L2, 5)[1:-1, 1:-1] for p in parts]
    # typical fruit radius in this image; no fixed object size is assumed
    minimum = np.sqrt(cfg.min_area_fraction * mask.size / np.pi)
    depths = [d.max() for d in distances if d.max() >= minimum]
    if not depths:
        return [], []
    radius = float(np.median(depths))

    instances, all_seeds = [], []
    for part, distance in zip(parts, distances):
        seeds = find_seeds(distance, radius, cfg)
        all_seeds.extend((x, y) for _, x, y in seeds)
        if len(seeds) <= 1:
            instances.append(part)
            continue
        markers = np.zeros(mask.shape, np.int32)
        markers[~part] = 1
        for index, (value, x, y) in enumerate(seeds, start=2):
            cv2.circle(markers, (x, y), max(2, int(value * 0.4)), index, -1)
        cv2.watershed(prepared.bgr, markers)
        # watershed leaves -1 boundary lines: give them back to a neighbour
        grown = np.where((markers > 1) & part, markers, 0).astype(np.float32)
        for _ in range(3):
            grown = np.where((grown == 0) & part, cv2.dilate(grown, _kernel(3)), grown)
        instances.extend(grown == index for index in range(2, len(seeds) + 2))
    return instances, all_seeds
