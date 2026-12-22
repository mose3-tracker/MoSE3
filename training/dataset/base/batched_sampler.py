# Adapted from VGGT (training/data/dynamic_dataloader.py), Copyright (c) Meta Platforms, Inc. and affiliates.
# VGGT License; see licenses/LICENSE-VGGT.
from typing import Optional

import numpy as np
from torch.utils.data import DistributedSampler, Sampler

class DynamicBatchSampler(Sampler):
    """
    A custom batch sampler that dynamically adjusts batch size, aspect ratio, and image number
    for each sample. Batches within a sample share the same aspect ratio and image number.
    """
    def __init__(self,
                 sampler,
                 resolution_num,
                 image_num_range,
                 epoch=0,
                 seed=42,
                 rank=0,
                 max_img_per_gpu=48,
                 random_query_frame=False,
                 sync_batch_shapes=True):
        """
        Initializes the dynamic batch sampler.

        Args:
            sampler: Instance of DynamicDistributedSampler.
            aspect_ratio_range: List containing [min_aspect_ratio, max_aspect_ratio].
            image_num_range: List containing [min_images, max_images] per sample.
            epoch: Current epoch number.
            seed: Random seed for reproducibility.
            max_img_per_gpu: Maximum number of images to fit in GPU memory.
            sync_batch_shapes: Use the same frame count and resolution schedule
                on every distributed rank.
        """
        self.sampler = sampler
        self.resolution_num = resolution_num
        self.image_num_range = image_num_range
        
        # Uniformly sample from the range of possible image numbers
        # For any image number, the weight is 1.0 (uniform sampling). You can set any different weights here.
        self.image_num_weights = {num_images: 1.0 for num_images in range(image_num_range[0], image_num_range[1]+1)}

        # Possible image numbers, e.g., [2, 3, 4, ..., 24]
        self.possible_nums = np.array([n for n in self.image_num_weights.keys()
                                       if self.image_num_range[0] <= n <= self.image_num_range[1]])
        
        # Normalize weights for sampling
        weights = [self.image_num_weights[n] for n in self.possible_nums]
        self.normalized_weights = np.array(weights) / sum(weights)

        # Maximum image number per GPU
        self.max_img_per_gpu = max_img_per_gpu
        self.random_query_frame = random_query_frame
        self.sync_batch_shapes = sync_batch_shapes

        self.rank = rank

        # Set the epoch for the sampler
        self.set_epoch(epoch + seed)


    def set_epoch(self, epoch, base_seed=777):
        """
        Sets the epoch for this sampler, affecting the random sequence.

        Args:
            epoch: The epoch number.
        """
        self.sampler.set_epoch(epoch)
        self.epoch = epoch
        resolution_seed = epoch * 100 + base_seed
        if not self.sync_batch_shapes:
            resolution_seed += self.rank
        self.resolution_rng = np.random.default_rng(resolution_seed)
        self.rng = np.random.default_rng(epoch * 100 + base_seed)

    def __iter__(self):
        """
        Yields batches of samples with synchronized dynamic parameters.

        Returns:
            Iterator yielding batches of indices with associated parameters.
        """
        sampler_iterator = iter(self.sampler)

        while True:
            try:
                # Frame count and resolution, the same on every rank with sync_batch_shapes, so no rank waits
                random_image_num = int(self.rng.choice(self.possible_nums, p=self.normalized_weights))
                resolution_idx = int(self.resolution_rng.choice(self.resolution_num))

                # Pick query frame for this batch
                if self.random_query_frame:
                    query_frame_idx = int(self.rng.integers(0, random_image_num))
                else:
                    query_frame_idx = 0

                # Update sampler parameters
                self.sampler.update_parameters(
                    resolution_idx=resolution_idx,
                    image_num=random_image_num,
                    query_frame_idx=query_frame_idx,
                )

                # Calculate batch size based on max images per GPU and current image number
                batch_size = self.max_img_per_gpu / random_image_num
                batch_size = np.floor(batch_size).astype(int)
                batch_size = max(1, batch_size)  # Ensure batch size is at least 1

                # Collect samples for the current batch
                current_batch = []
                for _ in range(batch_size):
                    try:
                        item = next(sampler_iterator)  # item is (idx, aspect_ratio, image_num)
                        current_batch.append(item)
                    except StopIteration:
                        break  # No more samples

                if not current_batch:
                    break  # No more data to yield

                yield current_batch

            except StopIteration:
                break  # End of sampler's iterator

    def __len__(self):
        return len(self.sampler) // self.image_num_range[0]            # dummy value because of dynamic batchsize


class DynamicDistributedSampler(DistributedSampler):
    """
    Extends PyTorch's DistributedSampler to include dynamic aspect_ratio and image_num
    parameters, which can be passed into the dataset's __getitem__ method.
    """
    def __init__(
        self,
        dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
    ):
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last
        )

        self.resolution_idx = None
        self.image_num = None
        self.query_frame_idx = 0

    def __iter__(self):
        """
        Yields a sequence of (index, resolution_idx, image_num, query_frame_idx).
        Relies on the parent class's logic for shuffling/distributing
        the indices across replicas, then attaches extra parameters.
        """
        indices_iter = super().__iter__()

        for idx in indices_iter:
            yield (idx, self.resolution_idx, self.image_num, self.query_frame_idx)

    def update_parameters(self, resolution_idx, image_num, query_frame_idx=0):
        """
        Updates dynamic parameters for each new epoch or iteration.

        Args:
            resolution_idx: The resolution index to set.
            image_num: The number of images to set.
            query_frame_idx: The query frame index for tracking.
        """
        self.resolution_idx = resolution_idx
        self.image_num = image_num
        self.query_frame_idx = query_frame_idx
