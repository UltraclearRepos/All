"""
Run reconstruction sweeps over method, priors, and true source scenarios.

Only these parameters are varied:
- reconstruction_method
- RECONSTRUCTION_PRIORS
- ACTIVITY_COMPONENT_THRESHOLD_FRACTION
- TRUE_SOURCE_SPECS
- NUM_ITERATIONS with HISTORY_INTERVAL
- NUM_MEASUREMENTS
"""

from itertools import product
import csv
import json
from pathlib import Path
import time

import numpy as np

from run_demo import ON_MOCK_DATA_DIR, make_default_config, run_experiment


RECONSTRUCTION_METHODS = [
    "map_em",
    "bsrem",
    # "mlem",
]


ITERATION_CASES = [
    {"name": "iter_50", "num_iterations": 10, "history_interval": 10},
    {"name": "iter_50", "num_iterations": 50, "history_interval": 50},
    {"name": "iter_100", "num_iterations": 100, "history_interval": 100},
    {"name": "iter_250", "num_iterations": 250, "history_interval": 250},
    {"name": "iter_500", "num_iterations": 500, "history_interval": 500},
    {"name": "iter_1000", "num_iterations": 1000, "history_interval": 1000},
    {"name": "iter_2000", "num_iterations": 2000, "history_interval": 2000},
]


NUM_MEASUREMENT_VARIANTS = [
    25,
    50,
    100,
]


ACTIVITY_COMPONENT_THRESHOLD_FRACTION_VARIANTS = [
    0.1,
    0.3,
    0.5,
    0.7,
]

# Available priors:
# tv: beta range: 3.5e-5 - 1e-3, epsilon range: 2e-4 - 2e-3 (both relative, see compute_prior_scales): Smoothed total variation; encourages compact, piecewise-smooth blobs with sharper boundaries.
# l1: beta range: 3.5e-5 - 3.5e-3 (relative): Adds sparsity pressure; discourages diffuse low activity spread across many voxels.

RECONSTRUCTION_PRIOR_VARIANTS = [
    [],
    [
        {"type": "l1", "beta": 3.5e-4},
        {"type": "tv", "beta": 3.5e-3, "epsilon": 2e-4},
    ],
    [
        {"type": "l1", "beta": 3.5e-4},
        {"type": "tv", "beta": 3.5e-4, "epsilon": 2e-4},
    ],
    [
        {"type": "l1", "beta": 3.5e-4},
        {"type": "tv", "beta": 3.5e-5, "epsilon": 2e-4},
    ],
    [
        {"type": "l1", "beta": 3.5e-3},
        {"type": "tv", "beta": 3.5e-3, "epsilon": 2e-4},
    ],
    [
        {"type": "l1", "beta": 3.5e-3},
        {"type": "tv", "beta": 3.5e-4, "epsilon": 2e-4},
    ],
    [
        {"type": "l1", "beta": 3.5e-3},
        {"type": "tv", "beta": 3.5e-5, "epsilon": 2e-4},
    ],
    [
        {"type": "l1", "beta": 3.5e-5},
        {"type": "tv", "beta": 3.5e-3, "epsilon": 2e-4},
    ],
    [
        {"type": "l1", "beta": 3.5e-5},
        {"type": "tv", "beta": 3.5e-4, "epsilon": 2e-4},
    ],
    [
        {"type": "l1", "beta": 3.5e-5},
        {"type": "tv", "beta": 3.5e-5, "epsilon": 2e-4},
    ],
]


TRUE_SOURCE_CASES = [
    {
        "name": "mine",
        "true_sources": [
            {"position": (-6.5, 2.6, -0.8), "activity_mbq": 67.80, "spread_cm": 1.8},
            {"position": (4.2, -1.2, 1.3), "activity_mbq": 79.10, "spread_cm": 1.2}
        ],
    },
    {
        "name": "1",
        "true_sources": [
            {"position": (-2.5, 1.5, -1.0), "activity_mbq": 56.50, "spread_cm": 1.2},
            {"position": (2.5, 1.0, 1.0), "activity_mbq": 50.85, "spread_cm": 1.0},
            {"position": (1.5, 5.0, -0.5), "activity_mbq": 90.40, "spread_cm": 0.5}
        ],
    },
    {
        "name": "2",
        "true_sources": [
            {"position": (0.0, -2.0, 0.0), "activity_mbq": 135.59, "spread_cm": 1.0},
            {"position": (0.0, 6.0, 0.0), "activity_mbq": 22.60, "spread_cm": 0.5},
            {"position": (-4.0, 2.0, 2.0), "activity_mbq": 67.80, "spread_cm": 0.8},
        ],
    },
    {
        "name": "3",
        "true_sources": [
            {"position": (-1.0, 0.0, 0.0), "activity_mbq": 225.99, "spread_cm": 2.0},
            {"position": (4.0, 4.0, 3.0), "activity_mbq": 39.55, "spread_cm": 0.5},
            {"position": (2.0, -3.0, -4.0), "activity_mbq": 56.50, "spread_cm": 0.7},
        ],
    },
]


FIXED_OVERRIDES = {
    "SEED": 11,
    "PRINT_GENERATED_COUNTS_TABLE": False,
}


OUTPUT_DIR = ON_MOCK_DATA_DIR / "multiPoint" / "visualizations"
OUTPUT_CSV = OUTPUT_DIR / "reconstruction_TV_l1_sweep.csv"
PAUSE_TOGGLE_KEY = "0"

SWEEP_CSV_COLUMNS = [
    "case_index",
    "source_case",
    "reconstruction_method",
    "prior_case",
    "iteration_case",
    "num_measurements",
    "num_iterations",
    "history_interval",
    "true_sources",
    "reconstruction_priors",
    "activity_component_threshold_fraction",
    "elapsed_seconds",
    "system_matrix_seconds",
    "transfer_seconds",
    "iteration_seconds",
    "true_total_activity",
    "reconstructed_total_activity",
    "scale_to_true_total",
    "shape_cosine",
    "shape_pearson",
    "true_component_count",
    "reconstructed_component_count",
    "matched_component_count",
    "extra_reconstructed_count",
    "missed_true_count",
    "centroid_distance_mean_cm",
    "centroid_distance_max_cm",
    "closest_voxel_distance_mean_cm",
    "activity_recovery_mean",
    "matched_reconstructed_voxels_mean",
    "matched_true_voxels_mean",
    "matched_voxel_count_ratio_mean",
    "matched_reconstructed_voxels_total",
    "matched_true_voxels_total",
    "matched_voxel_count_ratio_total",
]


class ConsoleCasePauseToggle:
    """Pause the sweep between cases when the toggle key is pending."""

    def __init__(self, toggle_key):
        self.toggle_key = str(toggle_key).lower()
        self.paused = False
        try:
            import msvcrt
        except ImportError:
            self.console = None
        else:
            self.console = msvcrt

    def print_help(self):
        """Explain the between-case pause shortcut."""
        if self.console is None:
            print("Between-case pause key is available only on Windows terminals.")
            return
        print(
            f"Press '{self.toggle_key}' during or between cases to pause before "
            "the next case; press it again to resume."
        )

    def _toggle(self):
        self.paused = not self.paused
        if self.paused:
            print(f"\nSweep paused. Press '{self.toggle_key}' to resume.")
            return
        print("\nSweep resumed.")

    def _consume_toggle_keys(self):
        if self.console is None:
            return
        while self.console.kbhit():
            key = self.console.getwch().lower()
            if key == self.toggle_key:
                self._toggle()

    def checkpoint(self):
        """Read pending key presses and wait only between sweep cases."""
        self._consume_toggle_keys()
        time.sleep(1.0)


def _csv_value(value):
    """Convert nested settings to compact CSV-safe values."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, separators=(",", ":"))
    return value


def prior_variant_name(priors):
    """Build a compact stable label from a list of prior dictionaries."""
    if not priors:
        return "no_priors"

    parts = []
    for prior in priors:
        prior_type = str(prior.get("type", "prior"))
        parameters = [
            f"{key}_{prior[key]}"
            for key in sorted(prior)
            if key != "type"
        ]
        parts.append("_".join([prior_type, *parameters]))
    return "__".join(parts).replace(".", "_")


def iter_sweep_cases():
    """Yield every method x prior x threshold x true-source x iteration x measurement combination."""
    for (
        method,
        reconstruction_priors,
        activity_component_threshold_fraction,
        source_case,
        iteration_case,
        num_measurements,
    ) in product(
        RECONSTRUCTION_METHODS,
        RECONSTRUCTION_PRIOR_VARIANTS,
        ACTIVITY_COMPONENT_THRESHOLD_FRACTION_VARIANTS,
        TRUE_SOURCE_CASES,
        ITERATION_CASES,
        NUM_MEASUREMENT_VARIANTS,
    ):
        overrides = {
            **FIXED_OVERRIDES,
            "reconstruction_method": method,
            "RECONSTRUCTION_PRIORS": reconstruction_priors,
            "ACTIVITY_COMPONENT_THRESHOLD_FRACTION": activity_component_threshold_fraction,
            "TRUE_SOURCE_SPECS": source_case["true_sources"],
            "NUM_ITERATIONS": iteration_case["num_iterations"],
            "HISTORY_INTERVAL": iteration_case["history_interval"],
            "NUM_MEASUREMENTS": num_measurements,
        }
        yield {
            "method": method,
            "prior_case": {
                "name": prior_variant_name(reconstruction_priors),
                "priors": reconstruction_priors,
            },
            "activity_component_threshold_fraction": float(
                activity_component_threshold_fraction
            ),
            "source_case": source_case,
            "iteration_case": iteration_case,
            "num_measurements": num_measurements,
            "overrides": overrides,
        }


def add_match_columns(row, component_matching):
    """Add only aggregate component metrics to one CSV row."""
    matches = list(component_matching.get("matches", []))
    reconstructed_voxels = np.asarray(
        [match["reconstructed_voxels"] for match in matches],
        dtype=float,
    )
    true_voxels = np.asarray(
        [match["true_voxels"] for match in matches],
        dtype=float,
    )
    voxel_ratios = reconstructed_voxels / np.maximum(true_voxels, 1.0)
    reconstructed_voxel_total = float(np.sum(reconstructed_voxels))
    true_voxel_total = float(np.sum(true_voxels))

    row.update(
        {
            "true_component_count": int(component_matching["true_component_count"]),
            "reconstructed_component_count": int(component_matching["reconstructed_component_count"]),
            "matched_component_count": int(component_matching["matched_component_count"]),
            "extra_reconstructed_count": int(component_matching["extra_reconstructed_count"]),
            "missed_true_count": int(component_matching["missed_true_count"]),
            "centroid_distance_mean_cm": float(component_matching["mean_centroid_distance_cm"]),
            "centroid_distance_max_cm": float(component_matching["max_centroid_distance_cm"]),
            "closest_voxel_distance_mean_cm": float(
                component_matching["mean_closest_voxel_distance_cm"]
            ),
            "activity_recovery_mean": float(component_matching["mean_activity_recovery_fraction"]),
            "matched_reconstructed_voxels_mean": (
                float(np.mean(reconstructed_voxels)) if len(reconstructed_voxels) else np.nan
            ),
            "matched_true_voxels_mean": (
                float(np.mean(true_voxels)) if len(true_voxels) else np.nan
            ),
            "matched_voxel_count_ratio_mean": (
                float(np.mean(voxel_ratios)) if len(voxel_ratios) else np.nan
            ),
            "matched_reconstructed_voxels_total": reconstructed_voxel_total,
            "matched_true_voxels_total": true_voxel_total,
            "matched_voxel_count_ratio_total": (
                reconstructed_voxel_total / max(true_voxel_total, 1.0)
                if len(matches)
                else np.nan
            ),
        }
    )


def summarize_run(case_index, case, experiment, elapsed_seconds):
    """Flatten one run into one CSV row."""
    similarity = experiment["activity_map_similarity"]
    component_matching = experiment["activity_component_matching"]
    result = experiment["result"]
    timings = result.get("timings", {})

    row = {
        "case_index": int(case_index),
        "source_case": case["source_case"]["name"],
        "reconstruction_method": case["method"],
        "prior_case": case["prior_case"]["name"],
        "iteration_case": case["iteration_case"]["name"],
        "num_measurements": int(case["num_measurements"]),
        "num_iterations": int(case["iteration_case"]["num_iterations"]),
        "history_interval": int(case["iteration_case"]["history_interval"]),
        "true_sources": _csv_value(case["source_case"]["true_sources"]),
        "reconstruction_priors": _csv_value(case["prior_case"]["priors"]),
        "activity_component_threshold_fraction": float(
            case["activity_component_threshold_fraction"]
        ),
        "elapsed_seconds": float(elapsed_seconds),
        "system_matrix_seconds": float(timings.get("system_matrix_seconds", np.nan)),
        "transfer_seconds": float(timings.get("transfer_seconds", np.nan)),
        "iteration_seconds": float(
            timings.get("mlem_iterations_seconds")
            or timings.get("mapem_iterations_seconds")
            or timings.get("bsrem_iterations_seconds")
            or np.nan
        ),
        "true_total_activity": float(similarity["true_total_activity"]),
        "reconstructed_total_activity": float(similarity["reconstructed_total_activity"]),
        "scale_to_true_total": float(similarity["scale_to_true_total"]),
        "shape_cosine": float(similarity["cosine_similarity"]),
        "shape_pearson": float(similarity["pearson_correlation"]),
    }
    add_match_columns(row, component_matching)
    return row


def ordered_columns(rows):
    """Return the fixed compact sweep CSV schema."""
    return SWEEP_CSV_COLUMNS


def write_rows(path, rows):
    """Append rows to CSV, writing the header only for a new file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    with path.open("a", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=ordered_columns(rows),
            extrasaction="ignore",
        )
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def main():
    default_config = make_default_config()
    rows = []
    cases = list(iter_sweep_cases())

    print(f"Running {len(cases)} reconstruction sweep cases")
    print(f"Output CSV: {OUTPUT_CSV}")
    print(
        "Component threshold variants: "
        f"{ACTIVITY_COMPONENT_THRESHOLD_FRACTION_VARIANTS}"
    )
    pause_toggle = ConsoleCasePauseToggle(PAUSE_TOGGLE_KEY)
    pause_toggle.print_help()

    for case_index, case in enumerate(cases, start=1):
        pause_toggle.checkpoint()
        started_at = time.perf_counter()
        experiment = run_experiment(overrides=case["overrides"])
        elapsed_seconds = time.perf_counter() - started_at

        row = summarize_run(
            case_index=case_index,
            case=case,
            experiment=experiment,
            elapsed_seconds=elapsed_seconds,
        )
        rows.append(row)

        print(
            f"[{case_index}/{len(cases)}] "
            f"sources={row['source_case']}, "
            f"method={row['reconstruction_method']}, "
            f"measurements={row['num_measurements']}, "
            f"iterations={row['num_iterations']}/{row['history_interval']}, "
            f"component_threshold={row['activity_component_threshold_fraction']:.3g}, "
            f"priors={row['prior_case']} -> "
            f"cosine={row['shape_cosine']:.4f}, "
            f"pearson={row['shape_pearson']:.4f}, "
            f"centroid_mean={row['centroid_distance_mean_cm']:.4f} cm, "
            f"elapsed={elapsed_seconds:.1f}s"
        )
        if case_index < len(cases):
            pause_toggle.checkpoint()

    write_rows(OUTPUT_CSV, rows)

    print()
    print("Done.")
    print(f"Rows written: {len(rows)}")
    print(f"CSV path: {OUTPUT_CSV}")
    print(f"Base SEED: {default_config['SEED']}")


if __name__ == "__main__":
    main()
