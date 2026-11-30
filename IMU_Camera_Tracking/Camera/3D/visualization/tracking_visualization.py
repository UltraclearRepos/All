
import cv2
import matplotlib.pyplot as plt
import numpy as np

from mapping.frame_folder import iterate_frames


def save_skin_mask_initialization_diagnostics(feature_matching, output_dir):
    """Save the initial seed and the first adaptive skin-mask result."""
    adaptive_skin_mask = feature_matching.adaptive_skin_mask
    if adaptive_skin_mask is None:
        return False
    frame = adaptive_skin_mask.initial_frame
    seed = adaptive_skin_mask.initial_seed
    valid = adaptive_skin_mask.initial_valid
    skin_mask_result = adaptive_skin_mask.initial_result
    if frame is None or seed is None or valid is None or skin_mask_result is None:
        return False
    skin_mask = skin_mask_result.mask

    output_dir.mkdir(parents=True, exist_ok=True)
    height, width = frame.shape[:2]
    roi_top = round(
        height * (1.0 - feature_matching.feature_roi_bottom_fraction)
    )
    roi_color = (255, 180, 0)

    seed_image = frame.copy()
    seed_image[:roi_top] = 0
    seed_image[~valid] = 0
    seed_overlay = seed_image.copy()
    seed_overlay[seed] = (0, 255, 255)
    seed_image = cv2.addWeighted(seed_overlay, 0.45, seed_image, 0.55, 0)
    cv2.line(seed_image, (0, roi_top), (width - 1, roi_top), roi_color, 2)
    cv2.putText(
        seed_image,
        "Initial skin seed (yellow): pixels used to learn skin colour",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    cv2.imwrite(str(output_dir / "skin_mask_initial_seed.png"), seed_image)

    result_image = np.zeros_like(frame)
    left, top, right, bottom = map(int, skin_mask_result.bounds)
    result_image[top:bottom, left:right] = frame[top:bottom, left:right]
    result_image[~valid] = 0
    cv2.line(result_image, (0, roi_top), (width - 1, roi_top), roi_color, 2)
    cv2.rectangle(
        result_image,
        (left, top),
        (right - 1, bottom - 1),
        roi_color,
        2,
    )
    contours, _ = cv2.findContours(
        skin_mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(result_image, contours, -1, (255, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(
        result_image,
        "Initial skin mask | cyan: bounds | magenta: mask boundary",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    cv2.imwrite(str(output_dir / "skin_mask_initial_result.png"), result_image)
    return True


def save_timing_diagnostics(rows, output_path, recording_name):
    stages = {
        "DISK feature extraction": "feature_extraction_ms",
        "Global map preparation": "global_map_projection_ms",
        "LightGlue matching": "lightglue_ms",
        "Optical flow": "optical_flow_ms",
        "PnP RANSAC": "pnp_ransac_ms",
        "PnP refinement": "pnp_refine_ms",
        "Map coverage": "map_coverage_ms",
        "Map update": "map_update_ms",
    }
    labels = []
    means = []
    medians = []
    p95_values = []
    for label, field in stages.items():
        values = np.array([row[field] for row in rows], dtype=float)
        values = values[np.isfinite(values)]
        if not len(values):
            continue
        labels.append(label)
        means.append(np.mean(values))
        medians.append(np.median(values))
        p95_values.append(np.percentile(values, 95))

    positions = np.arange(len(labels))
    bar_height = 0.25
    figure, axes = plt.subplots(1, 2, figsize=(18, 8))
    axes[0].barh(
        positions - bar_height,
        means,
        height=bar_height,
        label="Mean",
    )
    axes[0].barh(
        positions,
        medians,
        height=bar_height,
        label="Median",
    )
    axes[0].barh(
        positions + bar_height,
        p95_values,
        height=bar_height,
        label="95th percentile",
    )
    axes[0].set_yticks(positions, labels)
    axes[0].set_xlabel("Time [ms]")
    axes[0].set_title("Time by algorithm stage")
    axes[0].grid(axis="x")
    axes[0].legend()
    axes[0].invert_yaxis()

    frames = np.array([row["frame"] for row in rows])
    total_time = np.array(
        [row["tracking_time_ms"] for row in rows],
        dtype=float,
    )
    axes[1].plot(frames, total_time, color="black", label="Total tracking")
    for label, field in stages.items():
        values = np.array([row[field] for row in rows], dtype=float)
        if np.isfinite(values).any():
            axes[1].plot(frames, values, label=label, alpha=0.75)
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("Time [ms]")
    axes[1].set_title("Processing time per frame")
    axes[1].grid(True)
    axes[1].legend(fontsize=8)

    figure.suptitle(f"{recording_name}: tracking performance")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def project_map_points(
    map_points,
    result,
    tracker,
    frame_shape,
    feature_roi_bottom_fraction,
):
    if len(map_points) == 0:
        return np.empty((0, 2))

    rvec = cv2.Rodrigues(result["R"])[0]
    projected, _ = cv2.projectPoints(
        map_points,
        rvec,
        result["t"],
        tracker.camera_matrix,
        tracker.distortion,
    )
    projected = projected.reshape(-1, 2)

    camera_points = (result["R"] @ map_points.T).T + result["t"]
    height, width = frame_shape[:2]
    visible = camera_points[:, 2] > 0.0
    visible &= projected[:, 0] >= 0.0
    visible &= projected[:, 0] < width
    visible &= projected[:, 1] >= height * (
        1.0 - feature_roi_bottom_fraction
    )
    visible &= projected[:, 1] < height
    return projected[visible]


def save_mapping_feature_video(
    frames_dir,
    global_map,
    output_path,
    fps,
    feature_roi_bottom_fraction,
):
    """Render all detected skin features on their mapping frames.

    These are the same 2D features selected by the map builder before SfM,
    so the overlay does not depend on a reconstructed 3D pose.
    """
    frame_files = {frame_file.index: frame_file for frame_file in iterate_frames(frames_dir)}
    height, width = next(iter(frame_files.values())).read_image().shape[:2]
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {output_path}")

    roi_top = round(height * (1.0 - feature_roi_bottom_fraction))
    for frame_index, keypoints, selection_bounds, selection_contour in zip(
        global_map.mapping_frames,
        global_map.mapping_feature_keypoints,
        global_map.mapping_feature_bounds,
        global_map.mapping_feature_contours,
    ):
        frame = frame_files[int(frame_index)].read_image()
        keypoints = np.rint(keypoints).astype(np.int32)

        output = np.zeros_like(frame)
        left, top, right, bottom = selection_bounds.astype(int)
        output[top:bottom, left:right] = frame[top:bottom, left:right]
        cv2.line(
            output,
            (0, roi_top),
            (width - 1, roi_top),
            (255, 180, 0),
            2,
        )
        cv2.rectangle(
            output,
            (left, top),
            (right - 1, bottom - 1),
            (255, 180, 0),
            2,
        )
        if len(selection_contour):
            cv2.drawContours(
                output,
                [selection_contour.astype(np.int32)],
                -1,
                (255, 0, 255),
                2,
                cv2.LINE_AA,
            )
        for x, y in keypoints:
            cv2.circle(output, (x, y), 2, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(
            output,
            f"MAPPING | frame {int(frame_index)} | detected features: "
            f"{len(keypoints)}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            output,
            "Green: features selected for mapping",
            (12, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            output,
            "Cyan: adaptive skin ROI | Magenta: skin mask",
            (12, height - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 180, 0),
            2,
        )
        writer.write(output)

    writer.release()


def diagnostic_frame(
    frame,
    tracker,
    result,
    relative_positions,
    feature_roi_bottom_fraction,
    initialization_frames,
    initialization_min_landmarks,
    tracking_time_ms,
):
    height, width = frame.shape[:2]
    roi_top = round(height * (1.0 - feature_roi_bottom_fraction))
    adaptive_skin_mask = tracker.feature_matching.adaptive_skin_mask
    skin_mask_result = (
        None
        if adaptive_skin_mask is None
        else adaptive_skin_mask.last_result
    )
    skin_mask = None if skin_mask_result is None else skin_mask_result.mask
    selection_left = 0
    selection_top = roi_top
    selection_right = width
    selection_bottom = height
    selection_contour = None
    if skin_mask is not None and skin_mask.shape == frame.shape[:2]:
        (
            selection_left,
            selection_top,
            selection_right,
            selection_bottom,
        ) = map(int, skin_mask_result.bounds)
        contours, _ = cv2.findContours(
            skin_mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if contours:
            selection_contour = max(contours, key=cv2.contourArea)

    output = np.zeros_like(frame)
    output[
        selection_top:selection_bottom,
        selection_left:selection_right,
    ] = frame[
        selection_top:selection_bottom,
        selection_left:selection_right,
    ]
    cv2.line(
        output,
        (0, roi_top),
        (width - 1, roi_top),
        (255, 180, 0),
        2,
    )
    cv2.rectangle(
        output,
        (selection_left, selection_top),
        (selection_right - 1, selection_bottom - 1),
        (255, 180, 0),
        2,
    )
    if selection_contour is not None:
        cv2.drawContours(
            output,
            [selection_contour],
            -1,
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )
    cv2.putText(
        output,
        "Feature ROI below this line",
        (12, roi_top + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 180, 0),
        2,
    )
    cv2.putText(
        output,
        (
            f"Tracking: {tracking_time_ms:.1f} ms | "
            f"{1000.0 / tracking_time_ms:.1f} FPS"
        ),
        (max(12, frame.shape[1] - 360), 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )

    tracked = result is not None
    initializing = not tracker.initialized
    if tracked:
        color = (40, 200, 40)
        method = tracker.last_diagnostics.get(
            "tracking_method",
            "lightglue",
        )
        label = f"TRACKING - {method.replace('_', ' ').upper()}"
    elif initializing:
        color = (0, 180, 255)
        label = "WAITING FOR GLOBAL-MAP PNP"
    else:
        color = (30, 30, 220)
        label = "LOST"

    if tracked:
        projected_map_points = project_map_points(
            tracker.all_map_points(),
            result,
            tracker,
            frame.shape,
            feature_roi_bottom_fraction,
        )
        projected_inliers = project_map_points(
            result["inlier_map_points"],
            result,
            tracker,
            frame.shape,
            feature_roi_bottom_fraction,
        )

        for point in projected_map_points:
            cv2.circle(
                output,
                tuple(np.rint(point).astype(int)),
                1,
                (0, 255, 255),
                -1,
            )

        for point in projected_inliers:
            cv2.circle(
                output,
                tuple(np.rint(point).astype(int)),
                2,
                (0, 255, 0),
                -1,
            )

        for point in result["outlier_points"]:
            cv2.circle(
                output,
                tuple(np.rint(point).astype(int)),
                2,
                (0, 0, 255),
                -1,
            )

        position = relative_positions[-1]
        cv2.putText(
            output,
            f"XYZ: {position[0]:.1f}, {position[1]:.1f}, {position[2]:.1f} mm",
            (12, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )

        cv2.rectangle(output, (8, 84), (300, 181), (0, 0, 0), -1)
        legend = [
            (
                f"Map not detected: {len(projected_map_points) - len(projected_inliers)}",
                (0, 255, 255),
            ),
            (f"PnP inliers: {result['inliers']}", (0, 255, 0)),
            (f"PnP outliers: {len(result['outlier_points'])}", (0, 0, 255)),
            (
                f"Nearby associations: {result['nearby_associations']}",
                (255, 180, 0),
            ),
        ]
        for index, (text, text_color) in enumerate(legend):
            cv2.putText(
                output,
                text,
                (15, 105 + 23 * index),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                text_color,
                2,
            )

    elif initializing:
        diagnostics = tracker.last_diagnostics
        for point in diagnostics["initialization_points"]:
            cv2.circle(
                output,
                tuple(np.rint(point).astype(int)),
                2,
                (0, 255, 0),
                -1,
            )

        cv2.putText(
            output,
            "Waiting for global-map PnP",
            (12, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            output,
            f"Frames checked: {diagnostics['initialization_frames']}",
            (12, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )

    cv2.putText(output, label, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(
        output,
        "Cyan: adaptive skin ROI | Magenta: skin mask",
        (12, output.shape[0] - 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 180, 0),
        2,
    )
    cv2.putText(
        output,
        f"keyframes: {len(tracker.keyframes)} | landmarks: {len(tracker.landmarks)}",
        (12, output.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    return output
