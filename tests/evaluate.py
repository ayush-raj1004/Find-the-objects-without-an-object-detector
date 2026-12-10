"""Measure precision, recall, F1, count accuracy, FP, FN and time.

  python tests/evaluate.py                      # synthetic scenes
  python tests/evaluate.py --folder my_photos   # real: name.jpg + name.json
Annotation format: [{"label": "Apple", "bbox": [x, y, w, h]}, ...] original pixels.
A match needs the same class and IoU >= 0.5. Unknown never counts as correct.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests")]

import cv2  # noqa: E402

from config import Config  # noqa: E402
from main import detect  # noqa: E402
from make_scenes import all_scenes  # noqa: E402


def iou(a, b):
    inter = (max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
             * max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])))
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def match(predictions, truth, threshold=0.5):
    pairs = sorted(((iou(p["bbox"], t["bbox"]), i, j)
                    for i, p in enumerate(predictions) for j, t in enumerate(truth)
                    if p["label"] == t["label"]), reverse=True)
    used_p, used_t = set(), set()
    for score, i, j in pairs:
        if score >= threshold and i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
    tp = len(used_p)
    return tp, len(predictions) - tp, len(truth) - tp


def metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def folder_cases(folder):
    for annotation in sorted(Path(folder).glob("*.json")):
        for suffix in (".jpg", ".jpeg", ".png"):
            image = cv2.imread(str(annotation.with_suffix(suffix)))
            if image is not None:
                yield annotation.stem, image, json.loads(annotation.read_text())
                break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", help="folder of real annotated photos")
    parser.add_argument("--seed", type=int, default=0, help="change to get unseen scenes")
    args = parser.parse_args()
    cases = list(folder_cases(args.folder) if args.folder else all_scenes(args.seed))
    if not cases:
        raise SystemExit("no annotated images found")
    cfg, totals, exact = Config(), [0, 0, 0], 0
    print(f"{'scene':22}{'truth':>6}{'found':>6}{'TP':>4}{'FP':>4}{'FN':>4}"
          f"{'P':>7}{'R':>7}{'F1':>7}{'ms':>8}")
    times = []
    for name, image, truth in cases:
        start = time.perf_counter()
        detections, steps = detect(image, cfg)
        times.append((time.perf_counter() - start) * 1000)
        scale = steps["prepared"].scale
        predictions = [{"label": d.label, "bbox": [v / scale for v in d.candidate.bbox]}
                       for d in detections if d.label != "Unknown"]
        tp, fp, fn = match(predictions, truth)
        totals = [a + b for a, b in zip(totals, (tp, fp, fn))]
        exact += all(sum(p["label"] == c for p in predictions) == sum(t["label"] == c for t in truth)
                     for c in ("Apple", "Orange"))
        p, r, f1 = metrics(tp, fp, fn)
        print(f"{name:22}{len(truth):6}{len(predictions):6}{tp:4}{fp:4}{fn:4}"
              f"{p:7.2f}{r:7.2f}{f1:7.2f}{times[-1]:8.1f}")
    p, r, f1 = metrics(*totals)
    print(f"\nTOTAL TP={totals[0]} FP={totals[1]} FN={totals[2]}  precision={p:.3f} "
          f"recall={r:.3f} F1={f1:.3f}\nPer-class count exactly right: {exact}/{len(cases)} images"
          f"\nMean time {sum(times) / len(times):.1f} ms, max {max(times):.1f} ms")


if __name__ == "__main__":
    main()
