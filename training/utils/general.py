import torch


def move_to_device(batch, device, non_blocking=False):
    """Recursively move tensors in lists / dicts to ``device`` (no-op without CUDA)."""
    if torch.cuda.is_available():
        if torch.is_tensor(batch):
            return batch.to(device, non_blocking=non_blocking)
        elif isinstance(batch, list):
            return [move_to_device(item, device, non_blocking=non_blocking) for item in batch]
        elif isinstance(batch, dict):
            return {key: move_to_device(value, device, non_blocking=non_blocking) for key, value in batch.items()}
        else:
            return batch
    return batch
