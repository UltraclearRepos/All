from pathlib import Path

import cv2
import numpy as np


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

# Chessboard images (png/jpg) of one size, e.g. copied from input/camera/mapping/frames of a live session.
FRAMES_DIR = Path(__file__).resolve().parent / "calib_frames"
# Set as CAMERA_CALIBRATION in ../3D/config_orchestrator.py. An existing calibration is overwritten.
OUTPUT_DIR = Path(__file__).resolve().parent / "NewCamera_640_480_450focus"

SQUARES_X = 10
SQUARES_Y = 7
SQUARE_LENGTH_MM = 20.0

FRAME_STEP = 1  # Use every Nth image of FRAMES_DIR.
ALLOW_PARTIAL_CHESSBOARD = True
MINIMUM_INNER_CORNERS = (5, 4)  # Minimum rectangular fragment, not board dimensions.
MINIMUM_PARTIAL_CELL_CONTRAST = 20.0  # Grayscale levels, 0-255.
MAXIMUM_PARTIAL_CELL_SPREAD_RATIO = 0.5
OUTLIER_ERROR_MULTIPLIER = 2.0
SHOW_DETECTIONS = False
DETECTION_PREVIEW_DELAY_MS = 1

INNER_CORNERS = (SQUARES_X - 1, SQUARES_Y - 1)


def create_object_points(pattern_size=INNER_CORNERS):
    points = np.zeros(
        (pattern_size[0] * pattern_size[1], 3),
        dtype=np.float32,
    )
    points[:, :2] = np.mgrid[
        0:pattern_size[0],
        0:pattern_size[1],
    ].T.reshape(-1, 2)
    points[:, :2] *= SQUARE_LENGTH_MM
    return points


def detect_chessboard(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(gray, INNER_CORNERS, flags)
    if found:
        return True, corners, INNER_CORNERS
    if not ALLOW_PARTIAL_CHESSBOARD:
        return False, None, None

    found, corners, meta = cv2.findChessboardCornersSBWithMeta(
        gray,
        MINIMUM_INNER_CORNERS,
        flags | cv2.CALIB_CB_LARGER,
    )
    if not found or meta is None:
        return False, None, None

    rows, columns = meta.shape
    fits_board = (
        columns <= INNER_CORNERS[0] and rows <= INNER_CORNERS[1]
    ) or (
        columns <= INNER_CORNERS[1] and rows <= INNER_CORNERS[0]
    )
    pattern_size = (columns, rows)
    if not fits_board or len(corners) != rows * columns:
        return False, None, None
    if not is_valid_partial_grid(gray, corners, pattern_size):
        return False, None, None
    # Intrinsic calibration estimates a separate board pose for each view,
    # so a complete rectangular fragment may use its own local origin.
    return True, corners, pattern_size


def is_valid_partial_grid(gray, corners, pattern_size):
    """Reject grids spanning multiple squares between adjacent detections.

    A returned rectangular array does not guarantee adjacent physical corners.
    Sample cell interiors: valid cells should have alternating colors and be
    approximately uniform, even when lens distortion bends the grid lines.
    """
    columns, rows = pattern_size
    grid = corners.reshape(rows, columns, 2)
    if not np.isfinite(grid).all():
        return False
    unit_square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    sample_x, sample_y = np.meshgrid(
        np.linspace(0.2, 0.8, 5), np.linspace(0.2, 0.8, 5)
    )
    samples = np.stack([sample_x, sample_y], axis=-1).reshape(-1, 1, 2)
    samples = samples.astype(np.float32)
    cell_samples = []
    for row in range(rows - 1):
        for column in range(columns - 1):
            quad = np.array(
                [
                    grid[row, column], grid[row, column + 1],
                    grid[row + 1, column + 1], grid[row + 1, column],
                ],
                dtype=np.float32,
            )
            if not cv2.isContourConvex(quad) or cv2.contourArea(quad) <= 1.0:
                return False
            transform = cv2.getPerspectiveTransform(unit_square, quad)
            cell_samples.append(
                cv2.perspectiveTransform(samples, transform).reshape(-1, 2)
            )
    coordinates = np.asarray(cell_samples, dtype=np.float32)
    if not np.isfinite(coordinates).all():
        return False
    intensities = cv2.remap(
        gray, coordinates[:, :, 0], coordinates[:, :, 1], cv2.INTER_LINEAR
    ).astype(np.float64)
    medians = np.median(intensities, axis=1)
    parity = np.indices((rows - 1, columns - 1)).sum(axis=0).ravel() % 2
    contrast = abs(np.median(medians[parity == 0]) - np.median(medians[parity == 1]))
    spread = np.percentile(intensities, 90, axis=1) - np.percentile(intensities, 10, axis=1)
    return bool(
        contrast >= MINIMUM_PARTIAL_CELL_CONTRAST
        and np.all(spread <= MAXIMUM_PARTIAL_CELL_SPREAD_RATIO * contrast)
    )


def show_detection(frame, found, corners, pattern_size):
    preview = frame.copy()
    color = (0, 255, 0) if found else (0, 0, 255)

    if found:
        grid = corners.reshape(
            pattern_size[1],
            pattern_size[0],
            2,
        )
        for row in grid:
            cv2.polylines(
                preview,
                [np.rint(row).astype(np.int32)],
                False,
                color,
                1,
                cv2.LINE_AA,
            )
        for column in grid.transpose(1, 0, 2):
            cv2.polylines(
                preview,
                [np.rint(column).astype(np.int32)],
                False,
                color,
                1,
                cv2.LINE_AA,
            )
        for x, y in corners.reshape(-1, 2):
            cv2.circle(
                preview,
                (round(float(x)), round(float(y))),
                4,
                color,
                -1,
                cv2.LINE_AA,
            )

    if found:
        kind = "full" if len(corners) == np.prod(INNER_CORNERS) else "partial"
        status = f"{kind} chessboard: {pattern_size[0]} x {pattern_size[1]} corners"
    else:
        status = "chessboard not detected"
    cv2.putText(
        preview,
        status,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.imshow("Chessboard calibration detections", preview)
    cv2.waitKey(DETECTION_PREVIEW_DELAY_MS)


def collect_calibration_views(frames_dir):
    frame_paths = sorted(
        path for path in frames_dir.glob("*")
        if path.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    if not frame_paths:
        raise RuntimeError(f"No png/jpg images in {frames_dir}")

    image_size = None
    object_points = []
    image_points = []
    sampled_paths = frame_paths[::FRAME_STEP]
    full_view_count = 0
    partial_view_count = 0

    for path in sampled_paths:
        frame = cv2.imread(str(path))
        if frame is None:
            raise RuntimeError(f"Cannot read image: {path}")
        frame_size = (frame.shape[1], frame.shape[0])
        if image_size is None:
            image_size = frame_size
        elif frame_size != image_size:
            raise RuntimeError(
                f"{path.name} is {frame_size[0]} x {frame_size[1]}, "
                f"the images before it are {image_size[0]} x {image_size[1]}"
            )

        found, corners, pattern_size = detect_chessboard(frame)

        if SHOW_DETECTIONS:
            show_detection(frame, found, corners, pattern_size)

        if found:
            object_points.append(create_object_points(pattern_size))
            image_points.append(corners.astype(np.float32))
            if len(corners) == np.prod(INNER_CORNERS):
                full_view_count += 1
            else:
                partial_view_count += 1

    if SHOW_DETECTIONS:
        cv2.destroyAllWindows()
    print(f"Detected chessboard views: {full_view_count} full, {partial_view_count} partial")

    return (
        object_points,
        image_points,
        image_size,
        len(frame_paths),
        len(sampled_paths),
    )


def calibrate(object_points, image_points, image_size):
    return cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )


def view_reprojection_errors(
    object_points,
    image_points,
    camera_matrix,
    distortion,
    rotations,
    translations,
):
    errors = []
    for points_3d, points_2d, rotation, translation in zip(
        object_points,
        image_points,
        rotations,
        translations,
    ):
        projected, _ = cv2.projectPoints(
            points_3d,
            rotation,
            translation,
            camera_matrix,
            distortion,
        )
        residuals = projected.reshape(-1, 2) - points_2d.reshape(-1, 2)
        errors.append(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))
    return np.asarray(errors)


def remove_outlier_views(object_points, image_points, errors):
    maximum_error = np.median(errors) * OUTLIER_ERROR_MULTIPLIER
    keep = errors <= maximum_error
    filtered_object_points = [
        points for points, accepted in zip(object_points, keep) if accepted
    ]
    filtered_image_points = [
        points for points, accepted in zip(image_points, keep) if accepted
    ]
    return filtered_object_points, filtered_image_points, maximum_error


def main():
    (
        object_points,
        image_points,
        image_size,
        frame_count,
        sampled_frames,
    ) = collect_calibration_views(FRAMES_DIR)

    if len(object_points) < 10:
        raise RuntimeError(
            f"Only {len(object_points)} usable chessboard views were found"
        )

    detected_view_count = len(object_points)
    initial = calibrate(object_points, image_points, image_size)
    initial_errors = view_reprojection_errors(
        object_points,
        image_points,
        initial[1],
        initial[2],
        initial[3],
        initial[4],
    )
    object_points, image_points, maximum_error = remove_outlier_views(
        object_points,
        image_points,
        initial_errors,
    )

    rms, camera_matrix, distortion, rotations, translations = calibrate(
        object_points,
        image_points,
        image_size,
    )
    final_errors = view_reprojection_errors(
        object_points,
        image_points,
        camera_matrix,
        distortion,
        rotations,
        translations,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_DIR / "camera_matrix.npy", camera_matrix)
    np.save(OUTPUT_DIR / "dist_coeffs.npy", distortion)

    print(f"Images: {frame_count}")
    print(f"Used images: {sampled_frames}")
    print(f"Image size: {image_size[0]} x {image_size[1]}")
    print(
        f"Accepted chessboard views: "
        f"{len(object_points)} / {detected_view_count} detected"
    )
    print(f"Outlier threshold: {maximum_error:.4f} px")
    print(f"Calibration RMS: {rms:.4f} px")
    print(f"Mean view reprojection RMSE: {np.mean(final_errors):.4f} px")
    print(f"Maximum view reprojection RMSE: {np.max(final_errors):.4f} px")
    print("Camera matrix:")
    print(camera_matrix)
    print("Distortion coefficients:")
    print(distortion)
    print(f"Saved: {OUTPUT_DIR / 'camera_matrix.npy'}")
    print(f"Saved: {OUTPUT_DIR / 'dist_coeffs.npy'}")


if __name__ == "__main__":
    main()
