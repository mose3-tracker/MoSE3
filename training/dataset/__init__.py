import hydra
from torch.utils.data import DataLoader, Sampler

from training.dataset.base.batched_sampler import DynamicBatchSampler, DynamicDistributedSampler
from training.dataset.base.utils import sample_resolutions, unified_collate_fn
from training.utils.distributed import get_rank, get_world_size


class EvalDistributedSampler(Sampler):
    """Shard eval indices across ranks without padding or duplication."""

    def __init__(self, dataset, num_replicas=1, rank=0):
        self.dataset = dataset
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)

    def __iter__(self):
        yield from range(self.rank, len(self.dataset), self.num_replicas)

    def __len__(self):
        total = len(self.dataset)
        return (total - self.rank + self.num_replicas - 1) // self.num_replicas


def create_dataloader(cfg, mode):
    """Train: the weighted mix of ``cfg.train_dataset`` with per-batch frame count / resolution / query frame.
    Test: the concatenation of ``cfg.test_dataset.datasets``, sharded across ranks."""
    if mode == 'train':
        cfg_dataset = cfg.train_dataset
        cfg_dataloader = cfg.train_dataloader
        num_workers = cfg.train.num_workers
        prefetch_factor = cfg.train.get('prefetch_factor', 2)
    else:
        cfg_dataset = cfg.test_dataset
        cfg_dataloader = cfg.test_dataloader
        batch_size = cfg.test.batch_size
        num_workers = cfg.test.num_workers
        prefetch_factor = cfg.test.get('prefetch_factor', 2)

    if mode == 'train':
        # weights = clips drawn from each dataset per pass; `length` rescales them to a fixed total
        weights = cfg_dataset.weights
        if 'length' in cfg_dataset:
            dataset_length = cfg_dataset.length
            weight_sum = sum([v for k, v in weights.items()])
            new_weights = {}
            for dataset_name, weight in weights.items():
                new_weights[dataset_name] = max(int(weight / weight_sum * dataset_length), 1)
            weights = new_weights
            print(f'New weights for dataset (adjusting to dataset length {dataset_length}): {new_weights}')

        resolutions = sample_resolutions(aspect_ratio_range=cfg.train.aspect_ratio_range, pixel_count_range=cfg.train.pixel_count_range, patch_size=cfg.train.patch_size, num_resolutions=cfg.train.num_resolution, seed=777)
        print('Initialized resolution', resolutions)
        num_resolution = len(resolutions)
        datasets_all = []
        for dataset_name, weight in weights.items():
            dataset_i = hydra.utils.instantiate(cfg_dataset[dataset_name], resolution=resolutions)
            dataset_i.convert_attributes()
            datasets_all.append(weight @ dataset_i)
    else:
        datasets_all = []
        for dataset_name in cfg_dataset.datasets:
            dataset_i = hydra.utils.instantiate(cfg_dataset[dataset_name])
            dataset_i.convert_attributes()
            datasets_all.append(dataset_i)
    dataset = datasets_all[0]
    for dataset_ in datasets_all[1:]:
        dataset += dataset_
    world_size = get_world_size()
    rank = get_rank()

    if mode != 'train':
        sampler = None
        if world_size > 1:
            sampler = EvalDistributedSampler(dataset, num_replicas=world_size, rank=rank)

        loader_kwargs = dict(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=cfg_dataloader.shuffle if sampler is None else False,
            sampler=sampler,
            drop_last=cfg_dataloader.drop_last,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=unified_collate_fn,
        )
        if num_workers > 0:
            loader_kwargs["persistent_workers"] = False
            loader_kwargs["prefetch_factor"] = prefetch_factor
        return DataLoader(**loader_kwargs)

    # adapted from VGGT: each batch holds one clip of image_num_range frames, at most max_img_per_gpu frames per rank
    image_num_range = cfg.train.image_num_range
    print(f'Sampling frame number range from {image_num_range}')
    max_img_per_gpu = cfg.train.max_img_per_gpu if 'max_img_per_gpu' in cfg.train else image_num_range[0]
    print(f'Max frame number per rank {max_img_per_gpu}')
    if cfg.train.iters_per_epoch > 0:
        # an epoch draws at most (max_img_per_gpu // min frames) clips per step per rank; the mix must hold that many
        print('Needed batch number per epoch (per rank):', (max_img_per_gpu // image_num_range[0]) * cfg.train.iters_per_epoch)
        print('Dataset length per rank:', len(dataset) // world_size)
        assert (max_img_per_gpu // image_num_range[0]) * cfg.train.iters_per_epoch < len(dataset) // world_size

    sampler = DynamicDistributedSampler(dataset, num_replicas=world_size, seed=cfg.train.base_seed, shuffle=cfg_dataloader.shuffle, rank=rank, drop_last=cfg_dataloader.drop_last)
    random_query_frame = getattr(cfg.train, 'random_query_frame', False)
    sync_batch_shapes = cfg.train.get('sync_batch_shapes', True)
    print(f'Synchronize frame count and resolution across ranks: {sync_batch_shapes}')
    batch_sampler = DynamicBatchSampler(
        sampler,
        num_resolution,
        image_num_range,
        seed=cfg.train.base_seed,
        max_img_per_gpu=max_img_per_gpu,
        rank=rank,
        random_query_frame=random_query_frame,
        sync_batch_shapes=sync_batch_shapes,
    )

    loader_kwargs = dict(
        dataset=dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=unified_collate_fn,
    )
    if num_workers > 0:
        # ResizedDataset remaps its source indices in set_epoch(). Recreate workers
        # so they receive the new mapping instead of retaining the epoch-0 copy.
        loader_kwargs["persistent_workers"] = False
        loader_kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(**loader_kwargs)
