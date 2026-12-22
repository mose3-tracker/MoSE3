import math

import numpy as np
import torch
from torch.utils.data.dataloader import default_collate


def view_name(view, batch_index=None):
    def sel(x): return x[batch_index] if batch_index not in (None, slice(None)) else x
    db = sel(view['dataset'])
    label = sel(view['label'])
    instance = sel(view['instance'])
    return f"{db}/{label}/{instance}"


_VARIABLE_OBJECT_PAD_VALUES = {
    "object_se3_valid": False,
}


def _collate_variable_object_table(data, key):
    """Pad a variable-length per-object field to the batch-local maximum.

    Object/face columns are sample-local and maps already index those columns,
    so tail padding needs no index remapping. Invalid padded SE(3) matrices are
    identity with ``object_se3_valid=False``.
    """
    if key != "object_se3" and key not in _VARIABLE_OBJECT_PAD_VALUES:
        return None
    if any(item is None or not isinstance(item, (np.ndarray, torch.Tensor)) for item in data):
        return None
    if any(item.ndim < 1 for item in data):
        return None
    tail_shapes = [tuple(item.shape[1:]) for item in data]
    if len(set(tail_shapes)) != 1:
        return None

    max_objects = max(int(item.shape[0]) for item in data)
    padded = []
    for item in data:
        if int(item.shape[0]) == max_objects:
            padded.append(item)
            continue
        pad_shape = (max_objects - int(item.shape[0]),) + tuple(item.shape[1:])
        if isinstance(item, torch.Tensor):
            if key == "object_se3":
                pad = torch.eye(4, dtype=item.dtype, device=item.device).expand(pad_shape).clone()
            else:
                pad = torch.full(
                    pad_shape,
                    _VARIABLE_OBJECT_PAD_VALUES[key],
                    dtype=item.dtype,
                    device=item.device,
                )
            padded.append(torch.cat([item, pad], dim=0))
        else:
            if key == "object_se3":
                pad = np.broadcast_to(np.eye(4, dtype=item.dtype), pad_shape).copy()
            else:
                pad = np.full(pad_shape, _VARIABLE_OBJECT_PAD_VALUES[key], dtype=item.dtype)
            padded.append(np.concatenate([item, pad], axis=0))
    return default_collate(padded)


def unified_collate_fn(batch):
    if isinstance(batch[0], dict):
        batch = [batch]
    views_num = len(batch[0])
    if any(len(sample) != views_num for sample in batch):
        raise ValueError("all samples must contain the same number of views")

    # keep only the fields that every sample has (object_se3, for example, needs object labels)
    keys_by_view = []
    for i in range(views_num):
        common = set(batch[0][i])
        for sample in batch[1:]:
            common.intersection_update(sample[i])
        keys_by_view.append([key for key in batch[0][i] if key in common])

    batched_data = [
        {key: [sample[i][key] for sample in batch] for key in keys_by_view[i]}
        for i in range(views_num)
    ]

    for i in range(views_num):
        for key, data in batched_data[i].items():
            padded = _collate_variable_object_table(data, key)
            if padded is not None:
                batched_data[i][key] = padded
                continue
            try:
                batched_data[i][key] = default_collate(data)
            except Exception:
                batched_data[i][key] = data

    return batched_data


def _find_all_resolutions(
    aspect_ratio_range,
    pixel_count_range,
    patch_size
):
    """
    Find all possible resolutions that satisfy the given constraints.

    This function performs an exhaustive search instead of random sampling.

    Args:
        aspect_ratio_range (tuple): The range of aspect ratios (width / height).
        pixel_count_range (tuple): The range of total pixel counts (width * height).
        patch_size (int): The width and height must be divisible by this value.

    Returns:
        list of (int, int): A list of all valid (width, height) tuples.
    """
    min_ar, max_ar = aspect_ratio_range
    min_pixels, max_pixels = pixel_count_range
    
    if patch_size <= 0:
        raise ValueError("patch_size must be positive.")

    valid_resolutions = set()

    min_w_bound = int(math.sqrt(min_pixels * min_ar))
    max_w_bound = int(math.sqrt(max_pixels * max_ar))

    start_w = (min_w_bound // patch_size) * patch_size
    end_w = ((max_w_bound + patch_size - 1) // patch_size) * patch_size
    
    for width in range(start_w, end_w + 1, patch_size):
        if width == 0: continue

        h_from_ar_min = width / max_ar
        h_from_ar_max = width / min_ar
        
        h_from_pixels_min = min_pixels / width
        h_from_pixels_max = max_pixels / width

        min_h = max(h_from_ar_min, h_from_pixels_min)
        max_h = min(h_from_ar_max, h_from_pixels_max)

        start_h = math.ceil(min_h / patch_size) * patch_size
        end_h = math.floor(max_h / patch_size) * patch_size

        for height in range(start_h, end_h + 1, patch_size):
            if height == 0: continue
            pixels = width * height
            aspect_ratio = width / height
            if (min_pixels <= pixels <= max_pixels) and (min_ar <= aspect_ratio <= max_ar):
                valid_resolutions.add((width, height))

    return list(valid_resolutions)

def sample_resolutions(aspect_ratio_range=(0.5, 2.0), pixel_count_range=(250000, 500000), patch_size=1, num_resolutions=5, seed=None, base_resolution=[]):
    """
    Sample a list of random resolutions based on aspect ratio, pixel count constraints, 
    and ensure the width and height are divisible by patch_size.

    Args:
        aspect_ratio_range (tuple): The range of aspect ratios (width / height), e.g., (0.5, 2.0).
        pixel_count_range (tuple): The range of total pixel counts (width * height), e.g., (250000, 500000).
        patch_size (int): Ensure the output width and height are divisible by this value.
        num_resolutions (int): The number of resolutions to sample.

    Returns:
        list of (int, int): A list of (width, height) tuples representing the sampled resolutions.
    """
    rng = np.random.default_rng(seed=seed)
    resolutions = set(base_resolution)  # Use a set to ensure uniqueness

    if num_resolutions == -1:
        all_res = _find_all_resolutions(aspect_ratio_range, pixel_count_range, patch_size)
        resolutions.update(all_res)
        return sorted(list(resolutions))

    while len(resolutions) < num_resolutions:
        # Randomly sample an aspect ratio within the given range
        aspect_ratio = rng.uniform(*aspect_ratio_range)

        # Randomly sample a total pixel count within the given range
        pixel_count = rng.uniform(*pixel_count_range)

        # Compute height and width based on the sampled aspect ratio and pixel count
        height = math.sqrt(pixel_count / aspect_ratio)
        width = aspect_ratio * height

        # Round height and width to the nearest integers that are divisible by patch_size
        height = int(round(height / patch_size) * patch_size)
        width = int(round(width / patch_size) * patch_size)

        # Add the resolution to the set (duplicates are automatically ignored)
        resolutions.add((width, height))

    return list(resolutions)


def project_world_to_image(world_pts, pose, K, pose_is_c2w=True):
    """
    Project world points to pixels. Points behind the camera still get a (mirrored) pixel.

    Args:
        world_pts: World points ``[N, 3]``.
        pose: Camera pose ``[4, 4]``, c2w if ``pose_is_c2w`` else w2c.
        K: Pinhole intrinsics ``[3, 3]``.

    Returns:
        ``(uv, z_cam, projectable)``: pixels ``[N, 2]`` (-1 where none could be computed), signed camera
        depth ``[N]`` (< 0 behind), and ``[N]`` True where a pixel was computed (finite, |z| > 1e-8).
    """
    pose = np.asarray(pose)
    if pose_is_c2w:
        R_w2c = pose[:3, :3].T
        t_w2c = -R_w2c @ pose[:3, 3]
    else:
        R_w2c = pose[:3, :3]
        t_w2c = pose[:3, 3]

    pts_cam = world_pts @ R_w2c.T + t_w2c          # (N, 3)
    z = pts_cam[:, 2]
    # points behind the camera also get a pixel; only non-finite points and z near 0 do not
    projectable = np.isfinite(pts_cam).all(axis=1) & (np.abs(z) > 1e-8)

    uv = np.full((world_pts.shape[0], 2), -1.0, dtype=np.float32)
    uv[projectable, 0] = K[0, 0] * pts_cam[projectable, 0] / z[projectable] + K[0, 2]
    uv[projectable, 1] = K[1, 1] * pts_cam[projectable, 1] / z[projectable] + K[1, 2]
    return uv, z, projectable