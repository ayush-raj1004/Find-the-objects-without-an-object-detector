# Task 2: Find apples and oranges without an object detector

Training-free pipeline using Python 3.11, OpenCV, NumPy and Matplotlib. No learned
detector or segmentation model is used. (OpenCV k-means is only used to find the
background colours of the current image.)

> **Status:** the key test, a real photograph of 4-5 apples and 4-5
> oranges, has **not** been run yet. `input/fruits.jpg` is a synthetic scene.

## 1. Setup and run

    python3.11 -m venv .venv
    source .venv/bin/activate            # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python src/main.py --input input/fruits.jpg
    python tests/evaluate.py             # synthetic test suite

Outputs in `output/`: `annotated_result.jpg`, `detections.json`, `debug_stages.png`.
Options: `--output DIR`, `--no-debug`, `--no-background-model` (use when fruit
covers much of the image border). All thresholds are in `config.py`.

## 2. Choosing the approach

| Method | Good at | Fails at | Used for |
|---|---|---|---|
| Colour segmentation (HSV/LAB) | Fast, separates saturated fruit from dull background | Touching fruit of similar colour merges; sensitive to colour casts | Finding foreground |
| Contour analysis | Shape, size, boxes, rejecting clutter | A cluster has only one outline | Features and filtering |
| Watershed with distance markers | Splitting touching fruit | Over-splits noisy masks; cannot split heavy overlap with no neck | Instance separation |
| Feature matching (histograms, shape) | Explainable classification without training | Keypoint methods (ORB/SIFT) find little on smooth, textureless fruit | Classification |

**Selected:** colour + background model for foreground, red/orange/green split,
marker-controlled watershed, then weighted similarity on colour, texture and shape.
Each stage covers a weakness of another. Colour thresholding alone cannot reliably
separate every object.

**Touching and overlapping fruit**
1. Different colours (red apple on orange): split by hue, only when both parts are
   large compared with one fruit.
2. Same colour: distance-transform peaks give one seed per fruit. Two peaks with no
   real valley between them are merged. Watershed then follows image edges.
3. Heavy same-colour overlap (little or no neck in the outline) can still be counted
   as one. Boxes cover only the **visible** part of a hidden fruit.

## 3. Architecture

| Stage | What it does |
|---|---|
| Input | One colour image |
| Preprocessing | Resize to 640 px longest side; white balance from near-neutral pixels only; median and Gaussian filter |
| Colour conversion | HSV for hue masks; LAB to measure distance from the background |
| Foreground segmentation | (fruit-like hues) AND (differs from border colours); open, close, fill small holes |
| Instance separation | Hue split, distance transform, seeds, watershed, connected components |
| Contours and filtering | Reject by area, solidity, circularity, aspect ratio, size versus other fruit |
| Features | Area, perimeter, aspect, circularity, solidity, ellipse fill, Hu moments, hue-saturation histogram, peel texture |
| Classification | `0.65 colour + 0.15 texture + 0.20 shape`; low score or small margin gives Unknown |
| In-image matching | If both classes have confident examples, blend in histogram similarity to them |
| Duplicate removal | Box IoU, or containment confirmed by mask overlap |
| Output | Boxes, IDs, scores, counts, JSON |

The score is a **similarity score, not a probability**. Hu moments are reported in
the JSON but are not used for the decision. Adaptive (local) thresholding was left
out: on textured peel and busy backgrounds it responds to local detail rather than
whole objects, and the LAB background distance with low lightness weight already
handles gradual lighting changes.

## 4. Engineering challenges

| Challenge | Handling | Remaining risk |
|---|---|---|
| Similar colours (orange-red apple) | Texture and in-image matching | High: texture needs sharp focus |
| Different sizes | Thresholds relative to image and median fruit | A very small fruit next to large ones may be dropped or merged |
| Uneven light | Low lightness weight, hue-based features | Strong coloured light shifts hue |
| Shadows | Low saturation / same chroma as background | Coloured or glossy surfaces |
| Reflections | Hole filling; excluded from texture | Large glare can cut a fruit |
| Complex background | Border colour model, shape filters | Fruit-coloured objects touching fruit |
| False positives | Shape filters, Unknown class | Any round orange object (ball, cup lid) reads as Orange |
| Missed detections | Wide hue ranges, debug figure to find the failing stage | Yellow apples are not covered well |

On a production line, the largest gain comes from controlling the scene: matte
neutral belt, diffuse light, fixed camera height and locked exposure and white balance.

## 5. Testing and measured results

A detection counts as correct when class matches and box IoU >= 0.5. Unknown never
counts as correct.

### Measured on synthetic scenes (not real-world accuracy)

Nine scene types: 4+4, 5+5, touching, overlapping, dim warm light, uneven light,
wood, dark and cluttered backgrounds. 72 images from seeds 900-1600, generated
after the last logic and threshold changes:

| Metric | Value |
|---|---|
| True / false positives / false negatives | 628 / 1 / 4 |
| Precision / Recall / F1 | 0.998 / 0.994 / 0.996 |
| Time per image, mean / max | about 135-155 / 175-200 ms (two runs, 2 vCPU Xeon 2.3 GHz) |
| Peak process memory, one image | about 125 MB |

These scenes are clean spheres with flat colours, drawn by the same author as the
detector. They check the logic and **will overstate real performance**. Seeds 0-700
were used while debugging.

Count accuracy on seed 0: both per-class counts exact in 9/9 scenes. Rerun with
`python tests/evaluate.py --seed N`.

### Spot check on real photos (OpenCV sample images, not the task scene)

| Image | Result | Verdict |
|---|---|---|
| `orange.jpg`, one orange | Orange 1 | Correct |
| `apple.jpg`, one red-orange apple, yellowish light | Orange (0.86) | **Wrong class** |
| `fruits.jpg`, cut orange, whole orange partly visible, other produce | 8 Orange, 1 Unknown | **Wrong:** the cut slice is split into several boxes |

So: expect errors on orange-toned apples and on cut fruit (cut fruit is out of
scope). A high score does not mean the answer is right.

### Expected (not measured) on a real task photo

Good results are plausible for whole, matte-background, evenly lit fruit that is
separated or lightly touching. Heavy overlap, orange-red apples and busy backgrounds
will likely need tuning or fail.

### Evaluating real photos

Put `name.jpg` and `name.json` (`[{"label":"Apple","bbox":[x,y,w,h]}]`) in a folder:

    python tests/evaluate.py --folder my_photos

Cover the six scenarios, and keep some photos aside that are never used for tuning.

## 6. Edge deployment

- **Why light:** fixed image operations, no model file, no GPU. Cost grows roughly
  with pixel count; the working copy is about 1-2 MB per image layer.
- **Speed up:** crop to the belt region; run at 480-640 px; reuse a background model
  from an empty-belt frame instead of k-means per frame; run watershed only on blobs
  larger than one fruit; port hot paths to C++ if needed.
- **Real time:** capture in one thread and keep only the newest frame; call
  `detect(frame, cfg)`; lock camera exposure and white balance; trigger per part or
  track centroids so a fruit is counted once. On a Raspberry Pi class board expect it
  to be several times slower than the figures above (not measured).

## 7. Compared with trained detectors

A trained detector generally copes far better with occlusion, clutter, lighting and
variation inside a class. This pipeline's advantages are no labels, no training, and
every decision can be traced. A new product still needs new hue, texture and shape
settings; it does not generalise automatically.

## 8. Future improvements

1. Empty-belt reference frame for background subtraction.
2. Operator clicks one example of each product on day one to set its colour profile.
3. Ellipse or arc fitting to separate heavy overlaps.
4. Controlled lighting, or depth/NIR sensing for stacked objects.
5. Collect images in production and train a small model once labels exist.

## 9. Submission summary

I built a training-free pipeline for finding and labelling apples and oranges. It
learns the background colour from each image's border, keeps fruit-coloured regions,
separates touching fruit with colour splitting and marker-controlled watershed, and
classifies each region with a transparent weighted score of colour, peel texture and
shape, matching ambiguous regions against confident ones in the same image. It runs
on CPU in about 140-155 ms per image on my test machine. On synthetic scenes F1 was
0.996; this is not a real-world figure, and spot checks on real photos showed
failures on a red-orange apple and a cut orange. It is a prototype whose next step is
validation on photos from the actual camera and line.
