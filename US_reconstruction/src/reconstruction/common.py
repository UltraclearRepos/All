from pathlib import Path

import numpy as np
import torch


def validate_max_plane_dist(max_plane_dist):
    """Validate an optional perpendicular plane distance in millimetres."""
    if max_plane_dist is None:
        return None
    value = float(max_plane_dist)
    if not np.isfinite(value) or value < 0:
        raise ValueError("max_plane_dist must be finite and nonnegative, or None")
    return value


def compute_bounds_for_sequence(Ts, W, H, sx, sy, margin=5.0, center=True):
    cx = (W - 1) / 2.0
    cy = (H - 1) / 2.0

    corners_uv = np.array(
        [
            [0, 0],
            [W - 1, 0],
            [0, H - 1],
            [W - 1, H - 1],
            [cx, cy],
        ],
        dtype=np.float32,
    )

    if center:
        xy = np.stack(
            [
                (corners_uv[:, 0] - cx) * sx,
                (corners_uv[:, 1] - cy) * sy,
            ],
            axis=1,
        )
    else:
        xy = np.stack(
            [
                corners_uv[:, 0] * sx,
                corners_uv[:, 1] * sy,
            ],
            axis=1,
        )

    pts_local = np.c_[
        xy,
        np.zeros((len(corners_uv), 1), dtype=np.float32),
        np.ones((len(corners_uv), 1), dtype=np.float32),
    ]

    pts_world = np.einsum("tij,pj->tpi", Ts, pts_local)[:, :, :3]

    pmin = pts_world.reshape(-1, 3).min(axis=0) - margin
    pmax = pts_world.reshape(-1, 3).max(axis=0) + margin

    return pmin.astype(np.float32), pmax.astype(np.float32)


def compute_volume_geometry(Ts, W, H, sx, sy, voxel, center=True, margin=5.0):
    pmin, pmax = compute_bounds_for_sequence(
        Ts=Ts,
        W=W,
        H=H,
        sx=sx,
        sy=sy,
        margin=margin,
        center=center,
    )

    voxel = np.asarray(voxel, dtype=np.float32)
    origin = pmin.astype(np.float32)

    size = np.maximum(np.ceil((pmax - origin) / voxel).astype(np.int32), 1)
    Dx, Dy, Dz = int(size[0]), int(size[1]), int(size[2])

    return origin, voxel, Dx, Dy, Dz


def auto_chunk_pixels(Tn, device):
    if isinstance(device, str):
        device = torch.device(device)

    target_bytes = 700 * 1024 * 1024 if device.type == "cuda" else 256 * 1024 * 1024
    bytes_per_voxel = max(24 * int(Tn), 256)

    chunk = target_bytes // bytes_per_voxel
    chunk = max(2000, int(chunk))
    chunk = min(chunk, 100_000)

    return chunk


def make_world_points_block_flat(origin, voxel, Dx, Dy, Dz, start, end):
    ox, oy, oz = map(float, origin)
    vx, vy, vz = map(float, voxel)

    idx = np.arange(start, end, dtype=np.int64)

    yz_stride = Dx * Dz

    y = idx // yz_stride
    rem = idx % yz_stride
    x = rem // Dz
    z = rem % Dz

    xs = ox + (x.astype(np.float32) + 0.5) * vx
    ys = oy + (y.astype(np.float32) + 0.5) * vy
    zs = oz + (z.astype(np.float32) + 0.5) * vz

    return np.stack([xs, ys, zs], axis=1).astype(np.float32)


def save_reconstruction_npz(
    path_npz,
    volume,
    weights,
    voxel_size,
    origin,
    method,
    extra=None,
):
    path_npz = Path(path_npz)
    path_npz.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "volume": volume.astype(np.float32),
        "weights": weights.astype(np.float32),
        # NumPy volume axes are (z, y, x); keep spacing in the same order.
        "voxel_size": np.asarray(voxel_size, dtype=np.float32)[::-1],
        "origin_xyz": np.asarray(origin, dtype=np.float32),
        "method": np.array(method),
    }

    if extra:
        for k, v in extra.items():
            payload[k] = v

    np.savez_compressed(path_npz, **payload)


def nearest_sample_numpy(img, frame_idx, u, v):
    """
    img: (T,H,W)
    frame_idx, u, v: 1D arrays o tej samej długości.
    """
    Tn, H, W = img.shape

    ui = np.rint(u).astype(np.int32)
    vi = np.rint(v).astype(np.int32)

    inside = (
        (frame_idx >= 0)
        & (frame_idx < Tn)
        & (ui >= 0)
        & (ui < W)
        & (vi >= 0)
        & (vi < H)
    )

    vals = np.zeros_like(u, dtype=np.float32)

    idx = np.flatnonzero(inside)
    if idx.size > 0:
        vals[idx] = img[frame_idx[idx], vi[idx], ui[idx]]

    return vals, inside


def apply_validity(vals, inside, background_threshold, binary_input):
    if binary_input:
        thr = 0.5 if background_threshold is None else background_threshold
        valid = inside & (vals > thr)
        vals_use = valid.astype(np.float32)
    else:
        if background_threshold is None:
            valid = inside
        else:
            valid = inside & (vals > background_threshold)

        vals_use = np.where(valid, vals, 0.0).astype(np.float32)

    return vals_use, valid
