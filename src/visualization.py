"""Annotated output image and the intermediate debug figure."""
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLOURS = {"Apple": (60, 220, 60), "Orange": (255, 120, 0), "Unknown": (170, 170, 170)}  # BGR


def count_labels(detections):
    counts = {name: sum(d.label == name for d in detections) for name in COLOURS}
    counts["Total_fruit"] = counts["Apple"] + counts["Orange"]
    return counts


def draw_detections(image, detections, factor=1.0):
    """Draw on an un-corrected image; factor maps working to image pixels."""
    canvas = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    size = max(0.4, min(canvas.shape[:2]) / 1500)
    for det in detections:
        x, y, w, h = (round(v * factor) for v in det.candidate.bbox)
        colour = COLOURS[det.label]
        cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), (0, 0, 0), 4)
        cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), colour, 2)
        cv2.circle(canvas, tuple(round(v * factor) for v in det.candidate.centre), 3, colour, -1)
        text = f"{det.object_id} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(text, font, size, 1)
        tx = max(0, min(x, canvas.shape[1] - tw - 6))
        ty = y - 4 if y - th - 8 >= 0 else y + th + 6
        cv2.rectangle(canvas, (tx, ty - th - 4), (tx + tw + 6, ty + 3), colour, -1)
        cv2.putText(canvas, text, (tx + 3, ty), font, size, (0, 0, 0), 1, cv2.LINE_AA)
    counts = count_labels(detections)
    summary = (f"Apples: {counts['Apple']}   Oranges: {counts['Orange']}   "
               f"Total: {counts['Total_fruit']}   Unknown: {counts['Unknown']}")
    banner = np.zeros((40, canvas.shape[1], 3), np.uint8)
    (tw, _), _ = cv2.getTextSize(summary, font, 0.65, 1)
    scale = 0.65 * min(1.0, (canvas.shape[1] - 16) / tw)
    cv2.putText(banner, summary, (8, 27), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([banner, canvas])


def save_debug_figure(path, image, mask, instances, seeds, detections):
    labels = np.zeros(mask.shape, np.int32)
    for index, instance in enumerate(instances, start=1):
        labels[instance] = index
    contour_view = image.copy()
    cv2.drawContours(contour_view, [d.candidate.contour for d in detections], -1, (255, 255, 0), 2)
    figure, axes = plt.subplots(2, 2, figsize=(12, 9))
    panels = [
        (cv2.cvtColor(image, cv2.COLOR_BGR2RGB), "1. Resized input", None),
        (mask, "2. Foreground mask", "gray"),
        (np.ma.masked_equal(labels, 0), "3. Watershed instances and seeds", "tab20"),
        (cv2.cvtColor(contour_view, cv2.COLOR_BGR2RGB), "4. Accepted contours", None),
    ]
    for axis, (data, title, cmap) in zip(axes.ravel(), panels):
        axis.imshow(data, cmap=cmap, interpolation="nearest")
        axis.set_title(title)
        axis.axis("off")
    if seeds:
        xs, ys = zip(*seeds)
        axes[1, 0].plot(xs, ys, "kx")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
