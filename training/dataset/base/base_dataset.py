import numpy as np
import pandas as pd
import PIL
import torchvision.transforms as tvf
from omegaconf import OmegaConf

import training.utils.cropping as cropping
from training.dataset.base.easy_dataset import EasyDataset
from training.dataset.base.utils import view_name
from training.utils.geometry import depthmap_to_absolute_camera_coordinates

class BaseDataset(EasyDataset):
    def __init__(
        self,
        seed=2024,
        resolution=None,            # (width, height) or list of (width, height) or list of int
        aug_crop=False,             # False or int, slightly scale the image a bit larger than the target resolution
        aug_focal=False,            # False or float in [0, 1]
        z_far=0,
        frame_num=2,
        transform=tvf.ToTensor(),
        mode='train',
        shuffle=True,
    ):
        super().__init__()
        self._frame_num = frame_num

        self.transform = transform

        self.shuffle = shuffle

        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._set_resolutions(resolution)

        self.aug_crop = aug_crop
        self.aug_focal = aug_focal

        self.z_far = z_far

        self.dataset_label = 'BaseDataset'

        self.mode = mode

    @property
    def frame_num(self):
        return self._frame_num

    @frame_num.setter
    def frame_num(self, value):
        self._frame_num = int(value)
        # Automatically rebuild eval clip indices when frame_num changes after init
        if hasattr(self, 'eval_clip_indices') and len(self.eval_clip_indices) > 0:
            self.eval_clip_indices = self._build_eval_clip_indices()

    def convert_attributes(self):
        """
        Avoid memory leak caused by python list or python dict
        https://github.com/pytorch/pytorch/issues/13246
        """

        def _is_equivalent(original, converted):
            """
            Check if the converted data structure is equivalent to the original.
            """
            try:
                return original == converted
            except Exception:
                return False

        for attr_name in dir(self):
            if attr_name.startswith("__") or callable(getattr(self, attr_name)):
                continue
            
            attr_value = getattr(self, attr_name)
            
            if isinstance(attr_value, list):
                try:
                    converted_value = np.array(attr_value)
                    
                    if _is_equivalent(attr_value, converted_value.tolist()):
                        setattr(self, attr_name, converted_value)
                    else:
                        print(f"[{self.dataset_label}] <{attr_name}> conversion may not be equivalent, skipping.", flush=True)
                except ValueError as e:
                    print(f"[{self.dataset_label}] Error converting <{attr_name}>: {e}", flush=True)
            
            elif isinstance(attr_value, dict):
                try:
                    converted_value = pd.Series(attr_value)
                    if _is_equivalent(attr_value, converted_value.to_dict()):
                        setattr(self, attr_name, converted_value)
                    else:
                        print(f"[{self.dataset_label}] <{attr_name}> conversion may not be equivalent, skipping.", flush=True)
                except ValueError as e:
                    print(f"[{self.dataset_label}] Error converting <{attr_name}>: {e}", flush=True)

    def _set_resolutions(self, resolutions):
        assert resolutions is not None, 'undefined resolution'
        if OmegaConf.is_config(resolutions):
            resolutions = OmegaConf.to_object(resolutions)

        self._resolutions = []
        for resolution in resolutions:
            if isinstance(resolution, int):
                width = height = resolution
            else:
                width, height = resolution
            assert isinstance(width, int), f'Bad type for {width=} {type(width)=}, should be int'
            assert isinstance(height, int), f'Bad type for {height=} {type(height)=}, should be int'
            self._resolutions.append([width, height])

    def _sample_crop_aug_params(self, rng):
        """Sample ONE ``(crop_scale, crop_delta)`` for a whole clip.

        Passed to every ``_crop_resize_if_necessary`` call in a ``_get_views`` so
        all frames share one FOV/crop: keeps the query anchors aligned with the
        query image and matches inference (fixed intrinsics per clip). Drawn from
        ``self._rng`` so focal and crop share one reproducible stream.
        """
        crop_scale = None
        if self.aug_focal:
            crop_scale = self.aug_focal + (1.0 - self.aug_focal) * rng.beta(0.5, 0.5)  # beta, bi-modal
        crop_delta = 0
        if self.aug_crop and self.aug_crop > 1:
            crop_delta = int(rng.integers(0, self.aug_crop))
        return (crop_scale, crop_delta)

    def _sample_view_indices(self, total_frames, rng, start_frame=None):
        """Pick a temporal stride and the per-clip frame indices for one clip.

        Train (``self.mode == 'train'``): sample a stride from ``self.strides``
        (capped so the clip fits in ``total_frames``), then a random start offset.
        If the sequence is too short for the chosen stride (``max_start <= 0``),
        fall back to evenly spaced indices via ``np.linspace``.

        Eval (``self.mode != 'train'``): stride is fixed to 1 and the clip starts
        at ``start_frame`` (default 0; callers pass a value resolved from
        ``eval_clip_indices``).

        Args:
            total_frames: number of frames available in the sequence.
            rng: the per-dataset ``np.random.Generator`` (``self._rng``).
            start_frame: eval-only start index; ignored in train mode.

        Returns:
            ``(stride, start_frame, view_indices)`` where ``view_indices`` is an
            ``np.ndarray[int]`` of shape ``(frame_num,)``.
        """
        frame_num = self.frame_num
        if self.mode == 'train':
            max_possible_stride = (total_frames - 1) // max(frame_num - 1, 1)
            valid_strides = [s for s in self.strides if s <= max_possible_stride]
            stride = int(rng.choice(valid_strides)) if valid_strides else 1
            clip_span = (frame_num - 1) * stride
            max_start = total_frames - clip_span
            if max_start <= 0:
                # Sequence too short for this stride: evenly spaced fallback.
                start_frame = 0
                view_indices = np.linspace(0, total_frames - 1, frame_num, dtype=int)
            else:
                start_frame = int(rng.integers(0, max_start))
                view_indices = start_frame + np.arange(frame_num) * stride
        else:
            stride = 1
            start_frame = 0 if start_frame is None else int(start_frame)
            view_indices = start_frame + np.arange(frame_num) * stride
        return stride, start_frame, view_indices

    def _build_eval_clip_indices(self):
        """
        Fixed eval clips: up to ``num_eval_clips`` evenly spaced stride-1 starts per sequence, the first at 0.

        Returns:
            List of ``(seq_idx, start_frame)``, indexed by ``__len__`` and ``_get_views``.
        """
        eval_clip_indices = []
        for seq_idx, total_frames in enumerate(self._eval_seq_frame_counts()):
            max_start = max(total_frames - self.frame_num, 0)  # last stride-1 start that fits
            if max_start == 0 or self.num_eval_clips == 1:
                start_frames = np.array([0], dtype=int)
            else:
                start_frames = np.unique(
                    np.linspace(0, max_start, num=self.num_eval_clips, dtype=int)
                )
            for start_frame in start_frames:
                eval_clip_indices.append((seq_idx, int(start_frame)))
        return eval_clip_indices

    def _crop_resize_if_necessary(self, image, depthmap, intrinsics, resolution, rng=None, info=None, normal=None, far_mask=None, aug_params=None):
        """ This function:
            - first downsizes the image with LANCZOS inteprolation,
              which is better than bilinear interpolation in
        """
        if not isinstance(image, PIL.Image.Image):
            image = PIL.Image.fromarray(image)

        # crop to the largest window centered on the principal point
        W, H = image.size
        cx, cy = intrinsics[:2, 2].round().astype(int)
        min_margin_x = min(cx, W-cx)
        min_margin_y = min(cy, H-cy)
        assert min_margin_x > W/5, f'Bad principal point in view={info}'
        assert min_margin_y > H/5, f'Bad principal point in view={info}'
        l, t = cx - min_margin_x, cy - min_margin_y
        r, b = cx + min_margin_x, cy + min_margin_y
        crop_bbox = (l, t, r, b)
        image, depthmap, intrinsics, normal, far_mask = cropping.crop_image_depthmap(
            image,
            depthmap,
            intrinsics,
            crop_bbox,
            normal=normal,
            far_mask=far_mask,
        )

        target_resolution = np.array(resolution)
        # crop / FOV augmentation, drawn once per clip so that every frame gets the same crop
        crop_scale, crop_delta = aug_params
        if crop_scale is not None:
            image, depthmap, intrinsics, normal, far_mask = cropping.center_crop_image_depthmap(image, depthmap, intrinsics, crop_scale, normal=normal, far_mask=far_mask)

        # resize to the target resolution, plus crop_delta pixels to crop away
        if crop_delta > 0:
            target_resolution = target_resolution + crop_delta
        image, depthmap, intrinsics, normal, far_mask = cropping.rescale_image_depthmap(image, depthmap, intrinsics, target_resolution, normal=normal, far_mask=far_mask)

        # crop to the target resolution
        intrinsics2 = cropping.camera_matrix_of_crop(intrinsics, image.size, resolution, offset_factor=0.5)
        crop_bbox = cropping.bbox_from_intrinsics_in_out(intrinsics, intrinsics2, resolution)
        image, depthmap, intrinsics2, normal, far_mask = cropping.crop_image_depthmap(image, depthmap, intrinsics, crop_bbox, normal=normal, far_mask=far_mask)

        other = [x for x in [normal, far_mask] if x is not None]
        return image, depthmap, intrinsics2, *other
    
    def __getitem__(self, idx):
        query_frame_idx = 0
        if isinstance(idx, tuple):
            # from the batch sampler: (index, resolution index[, frame count[, query frame]])
            if len(idx) == 4:
                idx, ar_idx, frame_num, query_frame_idx = idx
                self.frame_num = frame_num
            elif len(idx) == 3:
                idx, ar_idx, frame_num = idx
                self.frame_num = frame_num
            else:
                idx, ar_idx = idx
        else:
            assert len(self._resolutions) == 1
            ar_idx = 0
        query_frame_idx = int(query_frame_idx)

        resolution = self._resolutions[ar_idx]

        error = None
        for _ in range(10):  # on a failed load, retry (train: with another random clip)
            try:
                views = self._get_views(idx, resolution, self._rng, query_frame_idx=query_frame_idx)

                if self.shuffle:
                    self._rng.shuffle(views)

                # check data-types
                for v, view in enumerate(views):
                    assert 'pts3d' not in view, f"pts3d should not be there, they will be computed afterwards based on intrinsics+depthmap for view {view_name(view)}"
                    view['idx'] = (idx, ar_idx, v)
                    view['query_frame_idx'] = np.int32(query_frame_idx)
                    view['dataset_label'] = self.dataset_label

                    assert 'camera_intrinsics' in view
                    if 'camera_pose' not in view:
                        view['camera_pose'] = np.full((4, 4), np.nan, dtype=np.float32)
                    else:
                        assert np.isfinite(view['camera_pose']).all(), f'NaN in camera pose for view {view_name(view)}'
                    assert 'pts3d' not in view
                    assert 'valid_mask' not in view
                    assert np.isfinite(view['depthmap']).all(), f'NaN in depthmap for view {view_name(view)}'
                    view['z_far'] = self.z_far
                    pts3d, valid_mask = depthmap_to_absolute_camera_coordinates(**view)

                    view['pts3d'] = pts3d
                    view['valid_mask'] = valid_mask & np.isfinite(pts3d).all(axis=-1)

                    view['depthmap'][~view['valid_mask']] = 0.0

                    assert view['valid_mask'].sum() > 0

                    if 'normal' not in view:
                        view['normal'] = None

                for view in views:
                    view['img'] = self.transform(view['img'])

            except Exception as e:
                views = None
                if hasattr(self, 'this_views_info'):
                    print(
                        f"Failed to load data from {self.dataset_label}-{idx} ({self.this_views_info}) for error {e}.", flush=True
                    )
                else:
                    print(
                        f"Failed to load data from {self.dataset_label}-{idx} for error {e}.", flush=True
                    )
                if self.mode == 'train':
                    idx = int(self._rng.integers(0, len(self)))
                error = e
            
            if views is not None:
                error = None
                break

        if views is None:
            raise error
        
        return views
