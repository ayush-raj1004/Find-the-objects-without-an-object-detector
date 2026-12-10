"""All tunable parameters. Lengths are in pixels of the resized working image."""
from dataclasses import dataclass, field


@dataclass
class Config:
    # --- preprocessing ---
    max_side: int = 640                 # longest side after resize (never upscales)
    median_ksize: int = 5               # removes sensor noise, keeps edges
    gaussian_ksize: int = 3
    white_balance: bool = True          # only uses near-neutral pixels as reference
    wb_max_gain: float = 1.35

    # --- colour masks, OpenCV HSV (H 0-179). Union = "could be fruit" ---
    hsv_ranges: dict = field(default_factory=lambda: {
        "red_low": ((0, 80, 40), (9, 255, 255)),
        "red_high": ((160, 70, 40), (179, 255, 255)),
        "orange": ((9, 100, 70), (25, 255, 255)),
        "yellow": ((25, 90, 80), (34, 255, 255)),
        "green": ((34, 70, 40), (85, 255, 255)),
    })

    # --- background model, learnt from the image border in LAB ---
    use_background_model: bool = True
    border_fraction: float = 0.04
    background_clusters: int = 3
    background_min_share: float = 0.12  # smaller border clusters are ignored
    background_distance: float = 16.0   # minimum LAB distance from background
    lightness_weight: float = 0.35      # low weight = tolerant to shadows

    # --- morphology and candidate filtering ---
    open_ksize: int = 5
    close_ksize: int = 7
    max_hole_fraction: float = 0.004    # holes (highlights, stems) up to this are filled
    min_area_fraction: float = 0.002    # of the image area
    max_area_fraction: float = 0.75
    min_area_vs_median: float = 0.18    # reject fragments far smaller than other fruit
    min_solidity: float = 0.60
    min_circularity: float = 0.30
    max_aspect_ratio: float = 2.3

    # --- splitting touching / overlapping fruit ---
    peak_window_fraction: float = 0.60  # of the median distance-peak radius
    min_peak_fraction: float = 0.45     # a seed must be this deep vs. median radius
    same_object_saddle: float = 0.93    # merge two seeds if the valley between is shallow
    colour_split: bool = True           # also split where red meets orange
    colour_split_min_share: float = 0.20

    # --- classification ---
    weights: dict = field(default_factory=lambda: {"colour": 0.65, "texture": 0.15, "shape": 0.20})
    orange_hue: tuple = (15.0, 7.0)     # (centre, tolerance), OpenCV hue units
    apple_red_hue: tuple = (1.0, 8.0)
    apple_green_hue: tuple = (42.0, 12.0)
    texture_pivot: float = 3.2          # peel roughness separating smooth from pitted
    texture_scale: float = 0.9
    min_confidence: float = 0.55        # below this -> Unknown
    min_margin: float = 0.08            # apple/orange scores closer than this -> Unknown
    use_in_image_matching: bool = True
    matching_weight: float = 0.20
    anchor_confidence: float = 0.75

    # --- duplicate removal ---
    duplicate_iou: float = 0.60
    duplicate_containment: float = 0.90
