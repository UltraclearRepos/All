from pathlib import Path

import numpy as np
import torch
from PIL import Image

from config_orchestrator import (
    SEGMENTATION_CHECKPOINT,
    SEGMENTATION_DEVICE,
    SEGMENTATION_MODEL_NAME,
    SEGMENTATION_TASKS,
)
from src.data_loading.frame_folder import iterate_frames
from src.segmentation.checkpoint import load_checkpoint
from src.segmentation.common import prepare_frame, resize_mask
from src.utils.logging import log_io


TASK_LABELS = {"thyroid": 1, "nodule": 2}


MASK_COLORS = np.asarray(
    [
        (230, 25, 75),
        (60, 180, 75),
        (255, 225, 25),
        (0, 130, 200),
        (245, 130, 48),
    ],
    dtype=np.float32,
)


def load_segmentation_model():
    device = torch.device(
        SEGMENTATION_DEVICE
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"[SEGMENT] loading {SEGMENTATION_CHECKPOINT} on {device}")
    model, settings = load_checkpoint(SEGMENTATION_CHECKPOINT, device)
    print(
        f"[SEGMENT] image_size={settings['image_size']}, "
        f"in_channels={settings['in_channels']}, "
        f"classes={settings['n_classes']}, "
        f"tasks={SEGMENTATION_TASKS}"
    )
    return model, settings, device


def check_segmentation_tasks():
    if not SEGMENTATION_TASKS or any(task not in TASK_LABELS for task in SEGMENTATION_TASKS):
        raise ValueError('SEGMENTATION_TASKS must select "thyroid", "nodule", or both')


@torch.inference_mode()
def predict_mask(frame, model, settings, device):
    """Segment one frame (H,W) -> uint16 labels (H,W)."""
    height, width = frame.shape
    mask = np.zeros((height, width), dtype=np.uint16)
    prepared = prepare_frame(frame, settings["image_size"])
    tensor = torch.from_numpy(prepared[None, None]).to(device, torch.float32)
    tensor = tensor.repeat(1, settings["in_channels"], 1, 1)

    outputs = model(tensor)
    # Fixed label order gives nodules priority, regardless of config list order.
    for task_name, class_id in TASK_LABELS.items():
        if task_name not in SEGMENTATION_TASKS:
            continue
        if task_name not in outputs:
            raise KeyError(
                f"Model has no '{task_name}' output; available: {sorted(outputs)}"
            )
        prediction = outputs[task_name].argmax(dim=1)[0].cpu().numpy()
        foreground = resize_mask(prediction, (height, width)) != 0
        mask[foreground] = class_id
    return mask


def save_overlay(frame, mask, path):
    low, high = np.percentile(frame[np.isfinite(frame)], (1.0, 99.0))
    if high - low < 1e-8:
        gray = np.zeros(frame.shape, dtype=np.uint8)
    else:
        gray = np.clip((frame - low) / (high - low), 0.0, 1.0)
        gray = np.nan_to_num(gray, nan=0.0)
        gray = np.rint(gray * 255.0).astype(np.uint8)

    overlay = np.repeat(gray[..., None], 3, axis=-1).astype(np.float32)
    for class_id in np.unique(mask):
        if class_id == 0:
            continue
        pixels = mask == class_id
        color = MASK_COLORS[(int(class_id) - 1) % len(MASK_COLORS)]
        overlay[pixels] = 0.55 * overlay[pixels] + 0.45 * color

    Image.fromarray(np.rint(overlay).astype(np.uint8), mode="RGB").save(path)


def segment_frames_folder(
    input_dir,
    output_npz,
    spacing_xy,
    images_dir=None,
):
    """Segment US frames one by one; they have no poses yet (tracked acquisition).

    Input: folder read by iterate_frames and spacing_xy (sx, sy) [mm/px].
    Output NPZ: labels (N,H,W) uint8 (0 background, 1 thyroid, 2 nodule) at the
    original frame size, frames (N,), timestamps (N,) and spacing_xy (2,).
    """
    log_io("SEGMENTATION (frames)", {"frames": input_dir}, {"labels": output_npz})
    check_segmentation_tasks()
    output_npz = Path(output_npz)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    if images_dir is not None:
        images_dir.mkdir(parents=True, exist_ok=True)

    model, settings, device = load_segmentation_model()
    masks = []
    frames = []
    timestamps = []
    for frame_file in iterate_frames(input_dir):
        frame = frame_file.read_image()
        frames.append(frame_file.index)
        timestamps.append(frame_file.read_timestamp())
        mask = predict_mask(frame, model, settings, device)
        masks.append(mask.astype(np.uint8))
        if images_dir is not None:
            save_overlay(frame, mask, images_dir / f"frame_{frame_file.index:06d}.png")
        if len(masks) % 50 == 0:
            print(f"[SEGMENT] frames {len(masks)}")

    labels = np.stack(masks)
    classes = np.unique(labels).astype(int)
    np.savez_compressed(
        output_npz,
        labels=labels,
        frames=np.asarray(frames, dtype=np.int64),
        timestamps=np.asarray(timestamps, dtype=np.float64),
        spacing_xy=np.asarray(spacing_xy, dtype=np.float64),
        model_name=np.array(SEGMENTATION_MODEL_NAME),
        checkpoint=np.array(str(SEGMENTATION_CHECKPOINT)),
        classes=classes,
    )
    print(f"[SEGMENT] {len(labels)} frames: {input_dir} -> {output_npz}; classes={classes.tolist()}")
    return output_npz
