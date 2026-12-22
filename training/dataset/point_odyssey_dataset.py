import os
import os.path as osp

import cv2
import numpy as np
from PIL import Image

from training.dataset.base.base_dataset import BaseDataset
from training.dataset.base.utils import project_world_to_image


# train sequences left out for data quality (heavy smoke, broken segmentation, characters without valid tracks)
EXCLUDED_SCENES = frozenset([
    "animal_s", "animal_smoke_",
    "animal1_s_", "animal1_s", "animal2_s", "animal3_s", "animal4_s", "animal6_s",
    "cab_e_ego2", "cab_e1_3rd", "cab_e1_ego2",
    "cab_h_bench_3rd", "cab_h_bench_ego2",
    "character0_f", "character0_f2", "character3_f", "character4_",
    "character5_", "character6",
    "cnb_dlab_0215_3rd", "cnb_dlab_0215_ego1",
    "cnb_dlab_0225_3rd", "cnb_dlab_0225_ego1",
    "dancingroom_3rd", "human_in_scene", "kg", "r5_new_f",
    "scene_d78_0318_3rd", "scene_d78_0318_ego1", "scene_d78_0318_ego2",
    "scene_j716_3rd", "scene_j716_ego1", "scene_j716_ego2",
    "scene1_0129", "seminar_h52_ego1",
])


class PointOdysseyDataset(BaseDataset):
    """
    PointOdyssey clips with 3D tracks from the downloaded anno.npz.

    Each track is anchored at the pixel where it lands in the query frame. Every frame's track maps hold, at
    that pixel, the track's world position, whether it is labeled and in view, and whether it is visible.
    """

    def __init__(
        self,
        data_root,
        strides=[1],
        split="val",
        num_eval_clips=1,
        drop_tracks_on_invalid_depth=False,
        **kwargs,
    ):
        """
        Args:
            drop_tracks_on_invalid_depth: also drop a track from train_supervision_mask at frame t when it
                projects onto a pixel without depth there (sky, smoke or no data). frame_valid_mask and
                visibility_map are unchanged.
        """
        super().__init__(**kwargs)
        self.data_root = data_root
        self.strides = strides
        self.split = split
        self.num_eval_clips = max(1, int(num_eval_clips))
        self.drop_tracks_on_invalid_depth = bool(drop_tracks_on_invalid_depth)
        self.dataset_label = 'PointOdyssey3D'

        all_names = sorted([
            fname for fname in os.listdir(osp.join(data_root, split))
            if osp.isdir(osp.join(data_root, split, fname)) and not fname.startswith(".")
        ])
        excluded_hit = [n for n in all_names if n in EXCLUDED_SCENES]
        after_exclude = [n for n in all_names if n not in EXCLUDED_SCENES]
        self.seq_names = self._filter_seqs_with_trajs_3d(after_exclude)
        n_no_trajs = len(after_exclude) - len(self.seq_names)
        self.eval_clip_indices = []
        if self.mode != "train" and self.split == "val":
            self.eval_clip_indices = self._build_eval_clip_indices()
        print(f"[{self.dataset_label}] Found {len(self.seq_names)} videos in {osp.join(data_root, split)} "
              f"(excluded {len(excluded_hit)} by EXCLUDED_SCENES, "
              f"{n_no_trajs} without valid trajs_3d)")
        if len(self.eval_clip_indices) > 0:
            print(f"[{self.dataset_label}] Built {len(self.eval_clip_indices)} eval clips "
                  f"from {len(self.seq_names)} sequences using {self.num_eval_clips} start(s) per sequence")

    def __len__(self):
        if self.mode != "train" and len(self.eval_clip_indices) > 0:
            return len(self.eval_clip_indices)
        return len(self.seq_names)

    def _eval_seq_frame_counts(self):
        counts = []
        for seq_name in self.seq_names:
            seq_dir = osp.join(self.data_root, self.split, seq_name)
            annot = np.load(osp.join(seq_dir, "anno.npz"))
            counts.append(self._get_total_frames(annot))
        return counts

    def _get_views(self, index, resolution, rng, query_frame_idx=0):
        if self.mode != "train" and len(self.eval_clip_indices) > 0:
            seq_index, start_frame = self.eval_clip_indices[index]
        else:
            seq_index, start_frame = index, None
        seq_dir = osp.join(self.data_root, self.split, self.seq_names[seq_index])
        clip = self._load_clip(seq_dir, rng, start_frame, query_frame_idx)
        tracks = self._tracks_valid_at_query(clip, query_frame_idx)

        # one crop / FOV augmentation for the whole clip. The query frame is cropped first to place the anchors
        aug_params = self._sample_crop_aug_params(rng)
        q = query_frame_idx
        _, _, K_q = self._load_cropped_frame(seq_dir, clip["view_indices"][q], clip["intrinsics"][q], resolution,
                                             aug_params)
        anchored, lin_idx = self._anchor_pixels(tracks["world"][q], clip["w2cs"][q], K_q, resolution)

        views = []
        for t in range(self.frame_num):
            img, depth, K = self._load_cropped_frame(seq_dir, clip["view_indices"][t], clip["intrinsics"][t],
                                                     resolution, aug_params)
            views.append({
                "img": img,
                "depthmap": depth,
                "camera_intrinsics": K.astype(np.float32),
                "camera_pose": np.linalg.inv(clip["w2cs"][t]).astype(np.float32),
                **self._track_maps(tracks["world"][t, anchored], tracks["valid"][t, anchored],
                                   tracks["visible"][t, anchored], clip["w2cs"][t], K, lin_idx, resolution),
            })

        if self.drop_tracks_on_invalid_depth:
            for view in views:
                self._drop_supervision_on_invalid_depth(view)
        if not any(view["train_supervision_mask"].any() for view in views):
            raise ValueError("No track supervision points remain in this clip after mask construction")
        return views

    def _load_clip(self, seq_dir, rng, start_frame, query_frame_idx):
        """
        Sample the clip's frames and slice the annotations: view_indices, world [S, P, 3] (track positions),
        valid and visible [S, P], intrinsics [S, 3, 3] and w2cs [S, 4, 4] (world-to-camera).
        """
        seq_name = osp.basename(seq_dir)
        annot = np.load(osp.join(seq_dir, "anno.npz"))
        # anno.npz is compressed and every annot[key] inflates it again, so each key is read once
        trajs_world = annot["trajs_3d"] if "trajs_3d" in annot else None
        if trajs_world is None or not self._is_trajs_3d_valid(trajs_world):
            raise ValueError(f"[{seq_name}] trajs_3d missing/invalid; sequence should have been filtered out at init")

        # train: random stride and start. Eval: stride 1 from the eval clip's start (BaseDataset._sample_view_indices)
        stride, start_frame, view_indices = self._sample_view_indices(
            int(trajs_world.shape[0]), rng, start_frame=start_frame)
        self.this_views_info = (
            f"seq={seq_name}, start_frame={int(start_frame) if start_frame is not None else None}, "
            f"stride={int(stride)}, query_frame_idx={int(query_frame_idx)}, "
            f"view_indices={view_indices.tolist()}"
        )
        return dict(
            view_indices=view_indices,
            world=trajs_world[view_indices],
            valid=annot["valids"][view_indices],
            visible=annot["visibs"][view_indices],
            intrinsics=annot["intrinsics"][view_indices],
            w2cs=annot["extrinsics"][view_indices],
        )

    @staticmethod
    def _tracks_valid_at_query(clip, query_frame_idx):
        """The clip's tracks that are labeled and visible at the query frame and finite in every frame."""
        finite = np.isfinite(clip["world"]).all(axis=(0, 2))
        keep = np.where(clip["valid"][query_frame_idx] & clip["visible"][query_frame_idx] & finite)[0]
        if keep.size == 0:
            raise ValueError("No valid finite query tracks after applying query validity/visibility filter")
        return {k: clip[k][:, keep] for k in ("world", "valid", "visible")}

    def _load_cropped_frame(self, seq_dir, frame_idx, K, resolution, aug_params):
        """One frame's RGB and depth, cropped and resized to resolution, and the new intrinsics."""
        rgb = np.array(Image.open(osp.join(seq_dir, "rgbs", f"rgb_{frame_idx:05d}.jpg")))
        depth = self._load_depth(seq_dir, frame_idx)
        return self._crop_resize_if_necessary(rgb, depth, K, resolution, aug_params=aug_params)

    @staticmethod
    def _anchor_pixels(world_q, w2c_q, K_q, resolution):
        """
        The tracks that land in the query image in front of the camera (mask over the tracks), and their
        query-frame pixel as a flat index into the H x W maps.
        """
        W, H = resolution
        uv, z, projectable = project_world_to_image(world_q, w2c_q, K_q, pose_is_c2w=False)
        u = np.floor(uv[:, 0] + 0.5).astype(int)
        v = np.floor(uv[:, 1] + 0.5).astype(int)
        anchored = projectable & (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not anchored.any():
            raise ValueError("No valid query tracks remain after projection into the processed query frame")
        return anchored, v[anchored] * W + u[anchored]

    @staticmethod
    def _track_maps(world, valid, visible, w2c, K, lin_idx, resolution):
        """
        One frame's track maps [H, W], each written at the tracks' query-frame pixels lin_idx:
            world_3d_map: world position
            frame_valid_mask: labeled, in front of the camera and in the image
            train_supervision_mask: labeled, in or out of the image or behind the camera
            visibility_map: visible, in front of the camera and in the image
        """
        W, H = resolution
        uv, z, projectable = project_world_to_image(world, w2c, K, pose_is_c2w=False)
        u = np.floor(uv[:, 0] + 0.5).astype(int)
        v = np.floor(uv[:, 1] + 0.5).astype(int)
        labeled = valid & projectable
        in_front = z > 0
        in_image = (u >= 0) & (u < W) & (v >= 0) & (v < H)

        world_map = np.zeros((H * W, 3), dtype=np.float32)
        in_view = np.zeros(H * W, dtype=bool)
        in_front_map = np.zeros(H * W, dtype=bool)
        behind = np.zeros(H * W, dtype=bool)
        visibility = np.zeros(H * W, dtype=bool)
        world_map[lin_idx] = world
        in_view[lin_idx] = labeled & in_front & in_image
        behind[lin_idx] = labeled & ~in_front
        in_front_map[lin_idx] = labeled & in_front
        visibility[lin_idx] = visible & projectable & in_front & in_image
        return {
            "world_3d_map": world_map.reshape(H, W, 3),
            "frame_valid_mask": in_view.reshape(H, W),
            "train_supervision_mask": (in_front_map | behind).reshape(H, W),
            "visibility_map": visibility.reshape(H, W),
        }

    @staticmethod
    def _drop_supervision_on_invalid_depth(view):
        """In place: drop a track from train_supervision_mask where it projects onto a pixel without depth."""
        sup = view["train_supervision_mask"]
        if not sup.any():
            return
        H, W = sup.shape
        ys, xs = np.where(sup)
        world_pts = view["world_3d_map"][ys, xs]                                    # [M, 3]
        K = view["camera_intrinsics"]
        w2c = np.linalg.inv(view["camera_pose"])
        cam = world_pts @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2]
        finite = np.isfinite(world_pts).all(axis=-1) & np.isfinite(z) & (z > 1e-4)
        u = np.full(world_pts.shape[0], -1.0, dtype=np.float32)
        v = np.full(world_pts.shape[0], -1.0, dtype=np.float32)
        u[finite] = K[0, 0] * cam[finite, 0] / z[finite] + K[0, 2]
        v[finite] = K[1, 1] * cam[finite, 1] / z[finite] + K[1, 2]
        iu = np.floor(u + 0.5).astype(int)
        iv = np.floor(v + 0.5).astype(int)
        # tracks that project outside the image keep their supervision
        idx = np.where(finite & (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H))[0]
        if idx.size == 0:
            return
        hits_invalid = view["depthmap"][iv[idx], iu[idx]] == 0
        sup[ys[idx[hits_invalid]], xs[idx[hits_invalid]]] = False

    def _load_depth(self, seq_dir, abs_idx):
        """
        Depth in meters. Raw 0 (no data) and 65535 (sky / far clip) become 0, which the point map then
        leaves out (depthmap_to_camera_coordinates keeps depth > 0).
        """
        path = osp.join(seq_dir, "depths", f"depth_{abs_idx:05d}.png")
        d16 = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
        if d16 is None:
            raise FileNotFoundError(f"Depth file not found or unreadable: {path}")
        depth = d16.astype(np.float32) / 65535.0 * 1000.0
        depth[(d16 == 0) | (d16 == 65535)] = 0.0
        return depth

    @staticmethod
    def _is_trajs_3d_valid(arr) -> bool:
        """True if arr (a trajs_3d already read) is a [T, N, 3] array with N > 0 and some finite value."""
        if arr.ndim != 3:
            return False
        if arr.shape[-1] != 3:
            return False
        if arr.shape[1] == 0:
            return False
        return bool(np.isfinite(arr).any())

    def _filter_seqs_with_trajs_3d(self, names):
        """The sequences in names whose annotations have a valid trajs_3d."""
        kept = []
        for name in names:
            seq_dir = osp.join(self.data_root, self.split, name)
            try:
                annot = np.load(osp.join(seq_dir, "anno.npz"))
            except Exception as e:
                print(f"[{self.dataset_label}] skip {name}: failed to open annotations ({e})")
                continue
            if "trajs_3d" in annot and self._is_trajs_3d_valid(annot["trajs_3d"]):
                kept.append(name)
        return kept

    @staticmethod
    def _get_total_frames(annot) -> int:
        """Frame count, from the first of trajs_3d, trajs_2d and valids that is present."""
        if "trajs_3d" in annot:
            arr = annot["trajs_3d"]
            if arr.ndim == 3 and arr.shape[-1] == 3:
                return int(arr.shape[0])
        if "trajs_2d" in annot:
            arr = annot["trajs_2d"]
            if arr.ndim == 3 and arr.shape[-1] == 2:
                return int(arr.shape[0])
        if "valids" in annot:
            arr = annot["valids"]
            if arr.ndim == 2:
                return int(arr.shape[0])
        raise ValueError(
            "Cannot determine total_frames: none of trajs_3d/trajs_2d/valids "
            "are present with a recognised shape."
        )
