"""Command-line entry point: python src/main.py --input input/fruits.jpg"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import cv2  # noqa: E402

from classification import assign_ids, classify, remove_duplicates  # noqa: E402
from config import Config  # noqa: E402
from feature_extraction import extract_features, passes_filters  # noqa: E402
from preprocessing import preprocess, resize_keep_aspect  # noqa: E402
from segmentation import foreground_mask, separate_instances  # noqa: E402
from visualization import count_labels, draw_detections, save_debug_figure  # noqa: E402


def detect(image, cfg):
    """Run the pipeline. Returns (detections, intermediates)."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected a 3-channel colour image")
    prepared = preprocess(image, cfg)
    mask = foreground_mask(prepared, cfg)
    instances, seeds = separate_instances(mask, prepared, cfg)
    gray = cv2.cvtColor(prepared.detail, cv2.COLOR_BGR2GRAY).astype("float32")
    candidates = [extract_features(i, prepared, gray) for i in instances]
    candidates = [c for c in candidates if c and passes_filters(c, mask.size, cfg)]
    if candidates:
        areas = sorted(c.area for c in candidates)
        typical = areas[len(areas) // 2]
        candidates = [c for c in candidates if c.area >= cfg.min_area_vs_median * typical]
    detections = assign_ids(remove_duplicates(classify(candidates, cfg), cfg))
    return detections, {"prepared": prepared, "mask": mask, "instances": instances, "seeds": seeds}


def to_record(det, scale):
    """One JSON entry, in ORIGINAL image coordinates."""
    c = det.candidate
    x, y, w, h = c.bbox
    return {
        "id": det.object_id,
        "label": det.label,
        "similarity_score": round(det.confidence, 3),
        "class_scores": {k: round(v, 3) for k, v in det.scores.items()},
        "bbox_xywh": [round(v / scale) for v in (x, y, w, h)],
        "centre_xy": [round(v / scale) for v in c.centre],
        "features": {
            "area_px": round(c.area / scale ** 2),
            "perimeter_px": round(c.perimeter / scale, 1),
            "aspect_ratio": round(c.aspect_ratio, 3),
            "circularity": round(c.circularity, 3),
            "solidity": round(c.solidity, 3),
            "median_hue": round(c.median_hue, 1),
            "texture": None if c.texture is None else round(c.texture, 2),
            "hu_moments": [round(v, 2) for v in c.hu_moments],
        },
    }


def run(input_path, output_dir, cfg, debug=True):
    image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image: {input_path}")
    start = time.perf_counter()
    detections, steps = detect(image, cfg)
    elapsed_ms = (time.perf_counter() - start) * 1000

    output_dir.mkdir(parents=True, exist_ok=True)
    prepared = steps["prepared"]
    view, view_scale = resize_keep_aspect(image, 1280)  # sharper than the working image
    annotated = draw_detections(view, detections, view_scale / prepared.scale)
    if not cv2.imwrite(str(output_dir / "annotated_result.jpg"), annotated):
        raise OSError(f"cannot write to {output_dir}")
    report = {
        "input": Path(input_path).name,
        "image_size_wh": [image.shape[1], image.shape[0]],
        "processing_time_ms": round(elapsed_ms, 1),
        "counts": count_labels(detections),
        "detections": [to_record(d, prepared.scale) for d in detections],
    }
    (output_dir / "detections.json").write_text(json.dumps(report, indent=2))
    if debug:
        save_debug_figure(output_dir / "debug_stages.png", prepared.detail, steps["mask"],
                          steps["instances"], steps["seeds"], detections)
    return report


def main():
    parser = argparse.ArgumentParser(description="Training-free apple/orange detector")
    parser.add_argument("--input", type=Path, default=ROOT / "input" / "fruits.jpg")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--no-debug", action="store_true", help="skip the stage figure")
    parser.add_argument("--no-background-model", action="store_true",
                        help="use when fruit covers much of the image border")
    args = parser.parse_args()
    cfg = Config(use_background_model=not args.no_background_model)
    try:
        report = run(args.input, args.output, cfg, debug=not args.no_debug)
    except (FileNotFoundError, ValueError, OSError, cv2.error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    counts = report["counts"]
    print(f"Apples : {counts['Apple']}\nOranges: {counts['Orange']}\n"
          f"Total  : {counts['Total_fruit']}  (unknown: {counts['Unknown']})\n"
          f"Time   : {report['processing_time_ms']} ms\nResults: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
