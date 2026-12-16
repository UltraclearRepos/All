from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np


@dataclass(frozen=True)
class SkinMaskResult:
    mask: np.ndarray
    bounds: np.ndarray


SKIN_MODEL_FILE = "skin_model.npz"  # in <mapping output>/map: the model learned while mapping
SEED_CORNER_NAMES = ("top_left", "top_right", "bottom_right", "bottom_left")
DEFAULT_SEED_CORNERS_FRACTION = {
    "top_left": (0.10, 0.15),
    "top_right": (0.10, 0.15),
    "bottom_right": (0.10, 0.15),
    "bottom_left": (0.10, 0.15),
}


def validate_seed_corners_fraction(seed_corners_fraction):
    """Return seed corners as {name: (x, y)} distances from nearest edges.

    Each corner is given as fractions of the frame size: x is the distance
    from its nearest vertical edge (left for *_left, right for *_right) and
    y the distance from its nearest horizontal edge (top for top_*, bottom
    for bottom_*).
    """
    if not isinstance(seed_corners_fraction, dict):
        raise ValueError("seed_corners_fraction must be a dict of corners")
    names = set(seed_corners_fraction)
    if names != set(SEED_CORNER_NAMES):
        raise ValueError(
            "seed_corners_fraction must contain exactly the corners "
            f"{', '.join(SEED_CORNER_NAMES)}; got {', '.join(sorted(names))}"
        )

    corners = {}
    for name in SEED_CORNER_NAMES:
        value = seed_corners_fraction[name]
        if len(value) != 2:
            raise ValueError(f"seed corner {name} must be [x, y]")
        x, y = float(value[0]), float(value[1])
        if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0):
            raise ValueError(
                f"seed corner {name} fractions must be in [0, 1), got {value}"
            )
        corners[name] = (x, y)

    for first, second, axis in (
        ("top_left", "top_right", 0),
        ("bottom_left", "bottom_right", 0),
        ("top_left", "bottom_left", 1),
        ("top_right", "bottom_right", 1),
    ):
        if corners[first][axis] + corners[second][axis] >= 1.0:
            raise ValueError(
                f"seed corners {first} and {second} overlap: their "
                f"{'x' if axis == 0 else 'y'} distances must sum below 1"
            )
    return corners


class AdaptiveSkinMask:
    """Learn skin from the first seed quadrilateral and mask it in every frame."""

    def __init__(
        self,
        seed_corners_fraction=None,
        cluster_count=3,
        processing_width=160,
        learning_rate=0.005,
    ):
        if not 0.0 <= learning_rate <= 1.0:
            raise ValueError("learning_rate must be between 0 and 1")
        self.seed_corners_fraction = validate_seed_corners_fraction(
            DEFAULT_SEED_CORNERS_FRACTION
            if seed_corners_fraction is None
            else seed_corners_fraction
        )
        self.cluster_count = cluster_count
        self.processing_width = processing_width
        self.learning_rate = float(learning_rate)

        self._centres = None
        self._scales = None
        self._distance_threshold = None
        self.last_result = None
        self.initial_frame = None
        self.initial_seed = None
        self.initial_valid = None
        self.initial_result = None

        self.compute_count = 0
        self.compute_seconds = 0.0

    @property
    def initialized(self):
        return self._centres is not None

    def save(self, path):
        """The learned skin model (colour clusters + threshold) -> path (.npz); False when
        nothing was learned yet."""
        if not self.initialized:
            return False
        np.savez(
            path,
            centres=self._centres,
            scales=self._scales,
            distance_threshold=self._distance_threshold,
        )
        return True

    def load(self, path):
        """Start from a saved skin model: no learning from the first frame, the model goes on
        adapting frame by frame (learning_rate)."""
        with np.load(path) as data:
            centres = np.asarray(data["centres"], dtype=np.float64)
            scales = np.asarray(data["scales"], dtype=np.float64)
            distance_threshold = float(data["distance_threshold"])
        if centres.shape != (self.cluster_count, 3) or scales.shape != centres.shape:
            raise ValueError(
                f"Skin model {path} has {centres.shape[0]} clusters, expected {self.cluster_count}"
            )
        self._centres, self._scales = centres, scales
        self._distance_threshold = distance_threshold

    @property
    def average_compute_ms(self):
        if self.compute_count == 0:
            return 0.0
        return 1000.0 * self.compute_seconds / self.compute_count

    def compute(self, frame, roi_top, aruco_exclusion_mask):
        started = perf_counter()
        try:
            return self._compute(frame, roi_top, aruco_exclusion_mask)
        finally:
            self.compute_count += 1
            self.compute_seconds += perf_counter() - started

    def _compute(self, frame, roi_top, aruco_exclusion_mask):
        height, width = frame.shape[:2]
        if aruco_exclusion_mask.shape != (height, width):
            raise ValueError("aruco_exclusion_mask must match the frame size")

        scale = min(1.0, self.processing_width / width)
        if scale < 1.0:
            processing_size = (round(width * scale), round(height * scale))
            processing_frame = cv2.resize(
                frame,
                processing_size,
                interpolation=cv2.INTER_AREA,
            )
            processing_aruco_mask = cv2.resize(
                aruco_exclusion_mask,
                processing_size,
                interpolation=cv2.INTER_NEAREST,
            )
            processing_roi_top = round(roi_top * scale)
        else:
            processing_frame = frame
            processing_aruco_mask = aruco_exclusion_mask
            processing_roi_top = roi_top

        processing_height, processing_width = processing_frame.shape[:2]
        valid = processing_aruco_mask.astype(bool).copy()
        valid[:processing_roi_top] = False
        features = self._features(processing_frame, valid)
        first_frame = not self.initialized

        seed = None
        if first_frame:
            seed = self._initial_seed(
                processing_height,
                processing_width,
                processing_roi_top,
                valid,
            )
            samples = features[seed]
            if len(samples) < 100:
                self.last_result = None
                return None
            self._centres, self._scales = self._fit_model(samples)
            seed_distances = self._distance(features, seed)
            self._distance_threshold = float(
                np.clip(np.percentile(seed_distances, 99.0), 7.0, 16.0)
            )

        distance = self._distance(features)
        candidate = (distance <= self._distance_threshold) & valid
        if first_frame:
            candidate[seed] = True

        candidate = cv2.morphologyEx(
            candidate.astype(np.uint8),
            cv2.MORPH_CLOSE,
            np.ones((9, 9), dtype=np.uint8),
        )
        candidate = cv2.morphologyEx(
            candidate,
            cv2.MORPH_OPEN,
            np.ones((4, 4), dtype=np.uint8),
        ).astype(bool)
        candidate &= valid

        selected = self._select_component(candidate, seed)
        if not np.any(selected):
            self.last_result = None
            return None

        if not first_frame:
            self._update_model(features, selected, distance)

        if scale < 1.0:
            selected = cv2.resize(
                selected.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        selected &= aruco_exclusion_mask.astype(bool)
        selected[:roi_top] = False

        mask_y, mask_x = np.nonzero(selected)
        result = SkinMaskResult(
            mask=selected,
            bounds=np.array(
                [mask_x.min(), mask_y.min(), mask_x.max() + 1, mask_y.max() + 1],
                dtype=np.int32,
            ),
        )

        if first_frame:
            self.initial_frame = frame.copy()
            self.initial_seed = cv2.resize(
                seed.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            self.initial_valid = aruco_exclusion_mask.astype(bool).copy()
            self.initial_valid[:roi_top] = False
            self.initial_result = SkinMaskResult(
                mask=result.mask.copy(),
                bounds=result.bounds.copy(),
            )

        self.last_result = result
        return result

    def _initial_seed(self, height, width, roi_top, valid):
        corners = self.seed_corners_fraction
        polygon = []
        for name in SEED_CORNER_NAMES:
            x_fraction, y_fraction = corners[name]
            # fillPoly includes polygon edges, so right/bottom coordinates
            # are the last included pixel (exclusive bound minus one).
            if name.endswith("right"):
                x = round(width * (1.0 - x_fraction)) - 1
            else:
                x = round(width * x_fraction)
            if name.startswith("bottom"):
                y = round(height * (1.0 - y_fraction)) - 1
            else:
                y = round(height * y_fraction)
            polygon.append(
                (min(width - 1, max(0, x)), min(height - 1, max(0, y)))
            )
        seed = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(seed, [np.asarray(polygon, dtype=np.int32)], 1)
        seed = seed.astype(bool)
        seed[:roi_top] = False
        seed &= valid
        return seed

    @staticmethod
    def _features(frame, valid):
        # Opponent colour ratios and frame-local standardisation reduce
        # exposure sensitivity without costly logarithms or percentiles.
        bgr = frame.astype(np.float32) + 8.0
        blue, green, red = cv2.split(bgr)
        channel_sum = blue + green + red
        features = np.empty_like(bgr)
        features[:, :, 0] = (red - green) / channel_sum
        features[:, :, 1] = (blue - green) / channel_sum
        features[:, :, 2] = 0.114 * blue + 0.587 * green + 0.299 * red

        centre, scale = cv2.meanStdDev(
            features,
            mask=valid.astype(np.uint8),
        )
        centre = centre.ravel()
        scale = np.maximum(scale.ravel(), np.array([0.01, 0.01, 8.0]))
        return ((features - centre) / scale).astype(np.float32)

    def _fit_model(self, samples):
        if len(samples) > 10000:
            samples = samples[::max(1, len(samples) // 10000)]

        # Splitting by luminance models textured dark skin without expensive
        # k-means and keeps cluster ordering stable during online updates.
        samples = samples[np.argsort(samples[:, 2])]
        groups = np.array_split(samples, self.cluster_count)
        centres = []
        scales = []
        for group in groups:
            centre = np.median(group, axis=0)
            scale = 1.4826 * np.median(np.abs(group - centre), axis=0)
            centres.append(centre)
            scales.append(np.maximum(scale, 0.12))
        return np.asarray(centres), np.asarray(scales)

    def _update_model(self, features, selected, distance):
        if self.learning_rate == 0.0:
            return

        confident = (
            selected
            & (distance <= 0.7 * self._distance_threshold)
        )
        samples = features[confident]
        if len(samples) < 100:
            return

        new_centres, new_scales = self._fit_model(samples)
        alpha = self.learning_rate
        self._centres = (
            (1.0 - alpha) * self._centres
            + alpha * new_centres
        )
        self._scales = (
            (1.0 - alpha) * self._scales
            + alpha * new_scales
        )

    def _distance(self, features, mask=None):
        samples = features if mask is None else features[mask]
        distance = np.full(samples.shape[:-1], np.inf, dtype=np.float32)
        for centre, scale in zip(self._centres, self._scales):
            cluster_distance = np.sum(((samples - centre) / scale) ** 2, axis=-1)
            distance = np.minimum(distance, cluster_distance)
        return distance

    @staticmethod
    def _select_component(candidate, seed):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            candidate.astype(np.uint8),
            connectivity=8,
        )
        if count <= 1:
            return np.zeros_like(candidate)
        if seed is None:
            label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        else:
            overlap = np.bincount(labels[seed], minlength=count)
            overlap[0] = 0
            label = int(np.argmax(overlap))
            if overlap[label] == 0:
                return np.zeros_like(candidate)
        return labels == label
