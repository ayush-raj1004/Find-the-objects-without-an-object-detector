"""Procedural test scenes with exact ground truth (visible-region boxes).

These are SYNTHETIC. They check geometry and logic, not real-world accuracy.
"""
import cv2
import numpy as np

W, H = 960, 720
APPLE_RED, APPLE_GREEN, ORANGE = (30, 25, 185), (45, 175, 130), (10, 135, 245)  # BGR


def background(kind, rng):
    if kind == "wood":
        grain = cv2.resize(rng.normal(0, 14, (90, 6)).astype(np.float32), (W, H))
        image = np.array((95, 135, 170), np.float32) + grain[..., None]
    elif kind == "dark":
        image = np.full((H, W, 3), (55, 50, 48), np.float32)
    else:
        image = np.full((H, W, 3), (215, 218, 220), np.float32)
    if kind == "clutter":
        for _ in range(90):
            x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
            colour = [float(v) for v in rng.integers(40, 230, 3)]
            if rng.random() < 0.5:
                cv2.rectangle(image, (x, y), (x + int(rng.integers(10, 70)),
                              y + int(rng.integers(6, 30))), colour, -1)
            else:
                cv2.line(image, (x, y), (x + int(rng.integers(-150, 150)),
                         y + int(rng.integers(-150, 150))), colour, int(rng.integers(2, 8)))
    return image


def draw_fruit(image, owner, index, x, y, r, colour, rng):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rx, ry = r * rng.uniform(0.96, 1.05), r * rng.uniform(0.92, 1.02)
    shadow = (((xx - x - r * 0.18) / rx) ** 2 + ((yy - y - r * 0.22) / ry) ** 2) <= 1
    image[shadow & (owner == 0)] *= 0.72
    d = ((xx - x) / rx) ** 2 + ((yy - y) / ry) ** 2
    disc = d <= 1
    light = np.clip(1.12 - 0.45 * np.sqrt(((xx - x + r * 0.3) / r) ** 2
                                          + ((yy - y + r * 0.3) / r) ** 2) * 0.8, 0.45, 1.12)
    surface = np.array(colour, np.float32) * light[..., None]
    rough = 11.0 if colour == ORANGE else 2.0
    noise = cv2.GaussianBlur(rng.normal(0, rough, (H, W)).astype(np.float32), (0, 0), 0.8)
    surface += noise[..., None] * (1.6 if colour == ORANGE else 1.0)
    glint = np.exp(-(((xx - x + r * 0.38) ** 2 + (yy - y + r * 0.38) ** 2) / (r * 0.11) ** 2))
    surface += glint[..., None] * 170
    image[disc] = surface[disc]
    owner[disc] = index
    if colour != ORANGE:
        cv2.line(image, (int(x), int(y - ry * 0.85)), (int(x + r * 0.15), int(y - ry * 1.12)),
                 (30, 55, 85), max(2, r // 12))


def scene(name, kind="plain", apples=4, oranges=4, layout="apart", gain=(1, 1, 1),
          gradient=0.0, seed=0):
    rng = np.random.default_rng(seed)
    image = background(kind, rng)
    owner = np.zeros((H, W), np.int32)
    labels = ["Apple"] * apples + ["Orange"] * oranges
    rng.shuffle(labels)
    cells = [(c, r) for r in range(3) for c in range(4)]
    picked = [cells[i] for i in rng.permutation(len(cells))[:len(labels)]]
    positions = [(150 + c * 220 + rng.uniform(-18, 18), 140 + r * 220 + rng.uniform(-18, 18),
                  int(rng.integers(62, 80))) for c, r in picked]
    if layout in ("touching", "overlap"):
        step = 1.96 if layout == "touching" else 1.45     # centre spacing in radii
        radius, positions = 68, []
        per_row = (len(labels) + 1) // 2
        for i in range(len(labels)):
            row, col = divmod(i, per_row)
            positions.append((480 + (col - (per_row - 1) / 2) * radius * step,
                              240 + row * 250 + rng.uniform(-8, 8), radius))
    for index, (label, (x, y, r)) in enumerate(zip(labels, positions), start=1):
        if label == "Orange":
            colour = ORANGE
        else:
            colour = APPLE_GREEN if rng.random() < 0.3 else APPLE_RED
        draw_fruit(image, owner, index, x, y, r, colour, rng)
    ramp = 1 - gradient * np.linspace(0, 1, W, dtype=np.float32)
    image = image * np.array(gain, np.float32) * ramp[None, :, None]
    image += rng.normal(0, 2.0, image.shape)
    truth = []
    for index, label in enumerate(labels, start=1):
        ys, xs = np.nonzero(owner == index)
        truth.append({"label": label, "bbox": [int(xs.min()), int(ys.min()),
                      int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1]})
    return name, np.clip(image, 0, 255).astype(np.uint8), truth


def all_scenes(seed_offset=0):
    specs = [
        ("plain_4x4", dict()),
        ("plain_5x5", dict(apples=5, oranges=5)),
        ("touching", dict(layout="touching", apples=5, oranges=5)),
        ("overlap", dict(layout="overlap")),
        ("dim_warm_light", dict(gain=(0.5, 0.62, 0.7))),
        ("uneven_light", dict(gradient=0.55, apples=5, oranges=5)),
        ("wood_background", dict(kind="wood")),
        ("dark_background", dict(kind="dark", apples=5, oranges=4)),
        ("cluttered_background", dict(kind="clutter")),
    ]
    return [scene(name, seed=seed_offset + i, **kw) for i, (name, kw) in enumerate(specs)]
