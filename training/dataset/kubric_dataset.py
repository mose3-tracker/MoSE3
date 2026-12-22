import os
import os.path as osp

import cv2
import numpy as np
from PIL import Image

from training.dataset.base.base_dataset import BaseDataset
from training.dataset.base.utils import project_world_to_image


class KubricDataset(BaseDataset):
    """
    Kubric clips (CoTracker3 release) with 3D tracks lifted from the 2D tracks and their depth.

    Each track is anchored at the pixel where it lands in the query frame. Every frame's track maps hold, at
    that pixel, the track's world position, whether it is valid and in view, and whether it is visible. With
    se3_enabled, each object's motion is also fitted to its GT tracks for the rigidity and SE(3) losses.
    """

    def __init__(
        self,
        data_root,
        strides=[1],
        se3_enabled=False,
        min_se3_points=8,
        se3_fit_residual_max_mean=0.05,
        se3_fit_residual_max_max=0.20,
        se3_fit_min_inlier_ratio=0.80,
        se3_fit_ransac_trials=16,
        se3_track_assignment_residual_max=0.05,
        split="train",
        holdout_ratio=0.01,
        split_seed=2024,
        mask_hdri_dome=False,
        hdri_dome_wall_z_thresh=0.5,
        **kwargs,
    ):
        """
        Args:
            se3_enabled: fit each object's motion (object_se3, object_idx_map) to the GT tracks.
            min_se3_points: fewest tracks an object needs at a frame for a fit.
            se3_fit_residual_max_mean, se3_fit_residual_max_max: a fit is rejected (the object is not one rigid
                body at that frame) if its inliers' mean or max residual is above these.
            se3_fit_min_inlier_ratio: fewest inliers a fit needs, as a fraction of the object's tracks.
            se3_fit_ransac_trials: RANSAC trials when the least-squares fit has too few inliers.
            se3_track_assignment_residual_max: a query-frame track keeps its object only if the object's
                fitted motion moves it within this distance of its GT in every frame.
            split, holdout_ratio, split_seed: 'train' or 'test', a random holdout_ratio of the sequences.
            mask_hdri_dome: leave out the pixels on the curved wall of the HDRI dome (needs se3_enabled).
        """
        super().__init__(**kwargs)
        self.data_root = data_root
        self.strides = strides

        self.se3_enabled = bool(se3_enabled)
        if self.se3_enabled:
            self.min_se3_points = int(min_se3_points)
            self.se3_fit_residual_max_mean = float(se3_fit_residual_max_mean)
            self.se3_fit_residual_max_max = float(se3_fit_residual_max_max)
            self.se3_fit_min_inlier_ratio = float(se3_fit_min_inlier_ratio)
            self.se3_fit_ransac_trials = int(se3_fit_ransac_trials)
            self.se3_track_assignment_residual_max = float(
                se3_track_assignment_residual_max
            )
            if not 0.0 < self.se3_fit_min_inlier_ratio <= 1.0:
                raise ValueError("se3_fit_min_inlier_ratio must be in (0, 1]")
            if self.se3_fit_ransac_trials < 0:
                raise ValueError("se3_fit_ransac_trials must be non-negative")
            if self.se3_track_assignment_residual_max <= 0.0:
                raise ValueError("se3_track_assignment_residual_max must be positive")

        self.split = str(split).lower()
        self.holdout_ratio = float(holdout_ratio)
        self.split_seed = int(split_seed)
        self.mask_hdri_dome = bool(mask_hdri_dome)
        self.hdri_dome_wall_z_thresh = float(hdri_dome_wall_z_thresh)
        if self.mask_hdri_dome and not self.se3_enabled:
            raise ValueError("mask_hdri_dome requires se3_enabled (segmentation map).")
        self.dataset_label = 'Kubric3DMotion'

        all_seq_names = sorted([
            fname for fname in os.listdir(data_root)
            if osp.isdir(osp.join(data_root, fname)) and not fname.startswith(".")
        ])
        total_count = len(all_seq_names)

        if total_count == 0:
            self.seq_names = []
            print(f"[{self.dataset_label}] Found 0 videos in {data_root}")
            return

        if self.holdout_ratio <= 0.0:
            holdout_count = 0
        else:
            holdout_count = int(np.ceil(total_count * self.holdout_ratio))
            holdout_count = min(max(holdout_count, 1), total_count)

        if self.split in {"all", "full"}:
            selected_idx = np.arange(total_count)
        else:
            perm = np.random.default_rng(self.split_seed).permutation(total_count)
            test_idx = perm[:holdout_count]
            train_idx = perm[holdout_count:]

            if self.split in {"train", "training"}:
                selected_idx = np.sort(train_idx)
            elif self.split in {"test", "val", "valid", "validation"}:
                selected_idx = np.sort(test_idx)
            else:
                raise ValueError(
                    f"Unsupported split={split}. Expected one of: "
                    "'train', 'test'/'val'/'valid', or 'all'."
                )

        self.seq_names = [all_seq_names[i] for i in selected_idx.tolist()]
        print(
            f"[{self.dataset_label}] Found {total_count} videos in {data_root}. "
            f"split={self.split}, holdout_ratio={self.holdout_ratio:.4f}, "
            f"split_seed={self.split_seed}, using {len(self.seq_names)} videos."
        )

    def __len__(self):
        return len(self.seq_names)

    def _get_views(self, index, resolution, rng, query_frame_idx=0):
        seq_name = self.seq_names[index]
        seq_dir = osp.join(self.data_root, seq_name)
        clip = self._load_clip(seq_dir, seq_name, rng)
        q = query_frame_idx

        # one crop / FOV augmentation for the whole clip. The query frame is cropped first to place the anchors
        aug_params = self._sample_crop_aug_params(rng)
        _, _, K_q = self._load_cropped_frame(seq_dir, clip["view_indices"][q], clip["intrinsics"][q], resolution,
                                             aug_params)

        # tracks with a finite query point; later frames are judged by their per-frame validity
        world, valid = self._tracks_in_world(clip)                                   # [S, N, 3], [S, N]
        at_query = np.isfinite(clip["coords"][:, q]).all(axis=1) & np.isfinite(clip["coords_depth"][:, q])
        world, valid, visible = world[:, at_query], valid[:, at_query], clip["visible"][at_query]
        anchor, q_uv, lin_idx = self._anchor_tracks(world[q], valid[q], visible[:, q], clip["poses"][q], K_q,
                                                    resolution)
        world, valid, visible = world[:, anchor], valid[:, anchor], visible[anchor]  # [S, K, 3], [S, K], [K, S]

        views, seg_maps = [], []
        for t in range(self.frame_num):
            img, depth, K = self._load_cropped_frame(seq_dir, clip["view_indices"][t], clip["intrinsics"][t],
                                                     resolution, aug_params)
            maps = self._track_maps(world[t], valid[t], visible[:, t], clip["poses"][t], K, lin_idx, resolution,
                                    depth.shape)
            if self.se3_enabled:
                seg_maps.append(self._resize_segmentation_with_intrinsics(
                    clip["segmentations"][t].astype(np.int32), clip["intrinsics"][t], K, resolution))
            if self.mask_hdri_dome:
                self._mask_hdri_dome_wall(maps, depth, K, clip["poses"][t], seg_maps[t])
            views.append({
                "img": img,
                "depthmap": depth,
                "camera_intrinsics": K.astype(np.float32),
                "camera_pose": clip["poses"][t].astype(np.float32),
                **maps,
            })

        if self.se3_enabled:
            self._add_object_labels(views, world, valid, q_uv, visible[:, q], seg_maps, clip["segmentations"],
                                    lin_idx, q)
        return views

    def _load_clip(self, seq_dir, seq_name, rng):
        """
        Sample the clip's frames and slice the annotations: view_indices, coords [N, S, 2] (track pixels),
        coords_depth [N, S] (distance from the camera center), visible [N, S], intrinsics [S, 3, 3], poses
        [S, 4, 4] (camera-to-world) and, with se3_enabled, segmentations [S, H, W].
        """
        arrs = np.load(osp.join(seq_dir, f"{seq_name}.npy"), allow_pickle=True).item()
        # train: random stride and start. Eval: stride 1 from frame 0 (BaseDataset._sample_view_indices)
        _, _, view_indices = self._sample_view_indices(arrs["coords"].shape[1], rng)
        cam = np.load(osp.join(seq_dir, f"{seq_name}_with_rank.npz"))
        intrinsics, poses = self._prepare_camera_params(
            cam["shared_intrinsics"], cam["extrinsics"][view_indices], view_indices
        )
        clip = dict(
            view_indices=view_indices,
            coords=arrs["coords"][:, view_indices],
            coords_depth=arrs["coords_depth"][:, view_indices],
            visible=np.logical_not(arrs["visibility"])[:, view_indices],  # the file stores occlusion
            intrinsics=intrinsics,
            poses=poses,
        )
        if self.se3_enabled:
            clip["segmentations"] = np.asarray(arrs["segmentations"][view_indices, ..., 0])
        return clip

    def _load_cropped_frame(self, seq_dir, frame_idx, K, resolution, aug_params):
        """One frame's RGB and depth, cropped and resized to resolution, and the new intrinsics."""
        rgb = np.array(Image.open(osp.join(seq_dir, "frames", f"{frame_idx:03d}.png")))
        depth = np.load(osp.join(seq_dir, "depths", f"{frame_idx:03d}.npy")).squeeze()
        return self._crop_resize_if_necessary(rgb, depth, K, resolution, aug_params=aug_params)

    def _tracks_in_world(self, clip):
        """Every track in world coordinates at every frame: world [S, N, 3] (0 where invalid) and valid [S, N]."""
        coords, coords_depth, intrinsics = clip["coords"], clip["coords_depth"], clip["intrinsics"]
        num_tracks = coords.shape[0]
        world = np.zeros((self.frame_num, num_tracks, 3), dtype=np.float32)
        valid = np.zeros((self.frame_num, num_tracks), dtype=bool)
        for t in range(self.frame_num):
            uv = coords[:, t].astype(np.float32)                                     # [N, 2]
            z = self._radial_depth_to_planar(uv, coords_depth[:, t].astype(np.float32), intrinsics[t])
            valid_t = np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z > 0)
            pts_cam = np.zeros((num_tracks, 3), dtype=np.float32)
            pts_cam[valid_t] = self._lift_frame_to_camera(uv[valid_t], z[valid_t], intrinsics[t])
            world[t, valid_t] = self._cam_to_world(pts_cam[valid_t], clip["poses"][t])
            valid[t] = valid_t
        return world, valid

    @staticmethod
    def _anchor_tracks(world_q, valid_q, visible_q, c2w_q, K_q, resolution):
        """
        The tracks to anchor: valid, visible and in front of the camera in the query image. Returns their
        indices, their query-frame pixels uv [K, 2], and those pixels as a flat index into the H x W maps.
        """
        W, H = resolution
        uv, z, projectable = project_world_to_image(world_q, c2w_q, K_q, pose_is_c2w=True)
        u = np.floor(uv[:, 0] + 0.5).astype(np.int32)
        v = np.floor(uv[:, 1] + 0.5).astype(np.int32)
        idx = np.where(projectable & (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H) & visible_q & valid_q)[0]
        return idx, uv[idx], v[idx] * W + u[idx]

    @staticmethod
    def _track_maps(world, valid, visible, c2w, K, lin_idx, resolution, image_hw):
        """
        One frame's track maps [H, W], each written at the tracks' query-frame pixels lin_idx:
            world_3d_map: world position, where the track is valid
            frame_valid_mask: valid, in front of the camera and in the image
            train_supervision_mask: valid, in or out of the image or behind the camera
            visibility_map: visible, in front of the camera and in the image
        """
        W_out, H_out = resolution
        uv, z, projectable = project_world_to_image(world, c2w, K, pose_is_c2w=True)
        u = np.floor(uv[:, 0] + 0.5).astype(int)
        v = np.floor(uv[:, 1] + 0.5).astype(int)
        H, W = image_hw
        labeled = valid & projectable
        in_front = z > 0
        in_image = (u >= 0) & (u < W) & (v >= 0) & (v < H)

        world_map = np.zeros((H_out * W_out, 3), dtype=np.float32)
        in_view = np.zeros(H_out * W_out, dtype=bool)
        visibility = np.zeros(H_out * W_out, dtype=bool)
        out_of_view = np.zeros(H_out * W_out, dtype=bool)
        behind = np.zeros(H_out * W_out, dtype=bool)
        world_map[lin_idx[labeled]] = world[labeled]
        in_view[lin_idx[labeled & in_front & in_image]] = True
        visibility[lin_idx] = visible & projectable & in_front & in_image
        out_of_view[lin_idx] = labeled & in_front & ~in_image
        behind[lin_idx] = labeled & ~in_front
        return {
            "world_3d_map": world_map.reshape(H_out, W_out, 3),
            "frame_valid_mask": in_view.reshape(H_out, W_out),
            "train_supervision_mask": (in_view | out_of_view | behind).reshape(H_out, W_out),
            "visibility_map": visibility.reshape(H_out, W_out),
        }

    def _mask_hdri_dome_wall(self, maps, depth, K, c2w, seg):
        """
        In place: leave out of every mask the pixels on the curved wall of Kubric's HDRI dome, i.e.
        segmentation 0 (the dome) above hdri_dome_wall_z_thresh in world z (the dome floor is at z = 0).
        """
        Hd, Wd = depth.shape
        ys, xs = np.mgrid[0:Hd, 0:Wd]
        uv = np.stack([xs.reshape(-1).astype(np.float32), ys.reshape(-1).astype(np.float32)], axis=-1)
        pts_world = self._cam_to_world(self._lift_frame_to_camera(uv, depth.reshape(-1), K), c2w)
        keep = ~((seg == 0) & (pts_world[..., 2].reshape(Hd, Wd) > self.hdri_dome_wall_z_thresh))
        for key in ("frame_valid_mask", "train_supervision_mask", "visibility_map"):
            maps[key] &= keep

    def _add_object_labels(self, views, world, valid, q_uv, visible_q, seg_maps, segmentations, lin_idx, q):
        """
        Add each view's object labels: object_idx_map [H, W] (each pixel's object column, -1 for none),
        object_se3 [M, 4, 4] (each object's motion from the query frame, rigidly fitted to its GT tracks; where
        unknown, the nearest known frame's) and object_se3_valid [M].
        """
        object_ids = self._discover_all_object_ids(segmentations)
        track_object_ids = self._assign_track_object_ids(q_uv, visible_q, seg_maps[q])
        object_se3, object_se3_valid = self._estimate_object_se3(world, valid, track_object_ids, object_ids, q)
        # segmentation id 0 is the static world: its motion is exactly identity, so it is not fitted
        background_cols = np.where(object_ids == 0)[0]
        if background_cols.size:
            object_se3[:, background_cols] = np.eye(4, dtype=np.float32)
            object_se3_valid[:, background_cols] = True
        object_se3_filled = self._fill_missing_object_se3(object_se3, object_se3_valid)

        # a query-frame track pixel keeps its object only if that object's fitted motion explains the track,
        # so the SE(3) loss never reads a GT motion that contradicts the track
        obj_to_col = {int(oid): i for i, oid in enumerate(object_ids.tolist())}
        track_cols = self._validate_track_object_assignments(
            world,
            valid,
            np.array([obj_to_col.get(int(obj_id), -1) for obj_id in track_object_ids], dtype=np.int32),
            object_se3,
            object_se3_valid,
            query_frame_idx=q,
            residual_thresh=self.se3_track_assignment_residual_max,
        )
        for t, view in enumerate(views):
            idx_map = self._object_idx_map(seg_maps[t], obj_to_col)
            if t == q:
                idx_map.reshape(-1)[lin_idx] = track_cols
            view["object_idx_map"] = idx_map
            # the same map: the static world already has its own column, gated by object_se3_valid
            view["object_idx_map_bg_static"] = idx_map.copy()
            view["object_se3"] = object_se3_filled[t].astype(np.float32)
            view["object_se3_valid"] = object_se3_valid[t].astype(bool)

    @staticmethod
    def _object_idx_map(seg, obj_to_col):
        """Each pixel's object column [H, W] from the segmentation, -1 for ids without a column."""
        idx_map = np.full(seg.shape, -1, dtype=np.int32)
        for seg_id in np.unique(seg):
            sid = int(seg_id)
            if sid in obj_to_col:
                idx_map[seg == sid] = obj_to_col[sid]
        return idx_map

    # ---- Object labels (se3_enabled) ----------------------------------

    def _resize_segmentation_with_intrinsics(self, seg_map, K_orig, K_new, resolution):
        """The segmentation warped like the image crop (from K_orig to K_new), nearest neighbor, 0 outside."""
        W_out, H_out = resolution
        scale, offset = self._get_scale_offset(K_orig, K_new)
        affine = np.array(
            [[scale, 0.0, offset[0]], [0.0, scale, offset[1]]],
            dtype=np.float32,
        )
        return cv2.warpAffine(
            seg_map, affine, (W_out, H_out),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(np.int32)

    def _assign_track_object_ids(self, coords_q, visibility_q, seg_q):
        """
        Each track's object id, read from the query-frame segmentation at its pixel coords_q [K, 2]; -1 if
        it is not visible or off the image. seg_q must be the resized segmentation that object_idx_map uses,
        or the fits and the per-pixel map disagree at object boundaries.
        """
        num_tracks = coords_q.shape[0]
        H, W = seg_q.shape
        labels = np.full((num_tracks,), -1, dtype=np.int32)
        for k in range(num_tracks):
            if not visibility_q[k]:
                continue
            u, v = coords_q[k]
            if not np.isfinite(u) or not np.isfinite(v):
                continue
            u_i = int(np.floor(u + 0.5))
            v_i = int(np.floor(v + 0.5))
            if 0 <= u_i < W and 0 <= v_i < H:
                labels[k] = int(seg_q[v_i, u_i])
        return labels

    def _estimate_object_se3(self, global_tracks, global_fit_mask, track_object_ids, object_ids, query_t):
        """
        Each object's motion from the query frame to every frame [S, M, 4, 4], rigidly fitted to the GT tracks
        assigned to it, and where the fit is valid [S, M].
        """
        S, _, _ = global_tracks.shape
        M = len(object_ids)
        object_se3 = np.tile(np.eye(4, dtype=np.float32)[None, None], (S, M, 1, 1))
        object_se3_valid = np.zeros((S, M), dtype=bool)

        for m, obj_id in enumerate(object_ids.tolist()):
            obj_mask = track_object_ids == int(obj_id)
            if not np.any(obj_mask):
                continue
            for t in range(S):
                pair_mask = obj_mask & global_fit_mask[query_t] & global_fit_mask[t]
                count = int(pair_mask.sum())
                if count < max(3, self.min_se3_points):
                    continue
                T = self._robust_rigid_fit(
                    global_tracks[query_t, pair_mask], global_tracks[t, pair_mask],
                    seed=1000003 * (m + 1) + 9176 * (t + 1) + count,
                )
                if T is not None:
                    object_se3[t, m] = T.astype(np.float32)
                    object_se3_valid[t, m] = True
        return object_se3, object_se3_valid

    def _robust_rigid_fit(self, src, dst, seed):
        """
        Rigid transform [4, 4] from src to dst [P, 3], refitted on its inliers, or None if too few points
        agree with one rigid motion or the inlier residual is too large.
        """
        count = src.shape[0]
        T = self._estimate_rigid_transform(src, dst)
        if T is None:
            return None
        # tracks on segmentation boundaries can carry a few points of another object, so fit the rigid
        # consensus instead of letting them reject the whole object
        resid = np.linalg.norm(src @ T[:3, :3].T + T[:3, 3] - dst, axis=-1)
        inliers = resid <= self.se3_fit_residual_max_mean
        min_inliers = max(
            max(3, self.min_se3_points),
            int(np.ceil(self.se3_fit_min_inlier_ratio * count)),
        )
        # least squares can be pulled far enough that even the true majority misses the threshold
        if int(inliers.sum()) < min_inliers and self.se3_fit_ransac_trials > 0:
            T, inliers = self._ransac_rigid_fit(src, dst, T, inliers, min_inliers, seed)
        if int(inliers.sum()) < min_inliers:
            return None

        if not inliers.all():
            T = self._estimate_rigid_transform(src[inliers], dst[inliers])
            if T is None:
                return None
            resid = np.linalg.norm(src @ T[:3, :3].T + T[:3, 3] - dst, axis=-1)
            inliers = resid <= self.se3_fit_residual_max_mean
            if int(inliers.sum()) < min_inliers:
                return None

        inlier_resid = resid[inliers]
        if (inlier_resid.mean() > self.se3_fit_residual_max_mean or
                inlier_resid.max() > self.se3_fit_residual_max_max):
            return None
        return T

    def _ransac_rigid_fit(self, src, dst, T, inliers, min_inliers, seed):
        """
        Deterministic RANSAC over 3-point samples: the transform with the most inliers, starting from (T,
        inliers), stopping once min_inliers agree.
        """
        count = src.shape[0]
        best_T, best_inliers = T, inliers
        generator = np.random.default_rng(seed)
        for _ in range(self.se3_fit_ransac_trials):
            sample_idx = generator.choice(count, size=3, replace=False)
            candidate_T = self._estimate_rigid_transform(src[sample_idx], dst[sample_idx])
            if candidate_T is None:
                continue
            candidate_resid = np.linalg.norm(src @ candidate_T[:3, :3].T + candidate_T[:3, 3] - dst, axis=-1)
            candidate_inliers = candidate_resid <= self.se3_fit_residual_max_mean
            if int(candidate_inliers.sum()) > int(best_inliers.sum()):
                best_T, best_inliers = candidate_T, candidate_inliers
            if int(best_inliers.sum()) >= min_inliers:
                break
        return best_T, best_inliers

    def _fill_missing_object_se3(self, object_se3, object_se3_valid):
        """
        A copy of object_se3 where each invalid (t, m) holds the transform of the nearest valid frame.
        Consumers must still gate on object_se3_valid.
        """
        filled = object_se3.copy()
        S, M = object_se3_valid.shape

        for m in range(M):
            valid_ts = np.where(object_se3_valid[:, m])[0]
            if valid_ts.size == 0:
                continue
            for t in range(S):
                if object_se3_valid[t, m]:
                    continue
                nearest_idx = valid_ts[np.argmin(np.abs(valid_ts - t))]
                filled[t, m] = object_se3[nearest_idx, m]

        return filled

    @staticmethod
    def _validate_track_object_assignments(
        global_tracks,
        global_fit_mask,
        initial_cols,
        object_se3,
        object_se3_valid,
        query_frame_idx,
        residual_thresh,
    ):
        """
        Each track's object column, kept only if that object's fitted motion moves the track's query point
        within residual_thresh of its GT in every frame where both are valid (at least 2); else -1.
        """
        S, K, _ = global_tracks.shape
        out = np.full(K, -1, dtype=np.int32)
        if K == 0:
            return out

        for col in np.unique(initial_cols[initial_cols >= 0]).tolist():
            track_idx = np.where(initial_cols == int(col))[0]
            frame_valid = (
                global_fit_mask[:, track_idx]
                & object_se3_valid[:, int(col), None]
            )
            if not np.any(frame_valid):
                continue

            src = global_tracks[query_frame_idx, track_idx]
            R = object_se3[:, int(col), :3, :3]
            tr = object_se3[:, int(col), :3, 3]
            pred = np.einsum("sij,kj->ski", R, src) + tr[:, None, :]
            residual = np.linalg.norm(pred - global_tracks[:, track_idx], axis=-1)
            residual = np.where(frame_valid, residual, -np.inf)
            max_residual = residual.max(axis=0)
            evidence_count = frame_valid.sum(axis=0)
            keep = (evidence_count >= 2) & (max_residual <= residual_thresh)
            out[track_idx[keep]] = int(col)
        return out

    def _discover_all_object_ids(self, segmentations):
        """The sorted object ids that appear in any frame's segmentation."""
        all_ids = set()
        for t in range(segmentations.shape[0]):
            all_ids.update(np.unique(segmentations[t]).tolist())
        all_ids = sorted(sid for sid in all_ids if sid >= 0)
        return np.array(all_ids, dtype=np.int32)

    def _estimate_rigid_transform(self, src, dst):
        """Least-squares rigid transform [4, 4] from src to dst [P, 3] (Kabsch), or None if it fails."""
        if src.shape[0] < 3:
            return None

        src_centroid = src.mean(axis=0)
        dst_centroid = dst.mean(axis=0)
        src_centered = src - src_centroid
        dst_centered = dst - dst_centroid

        h_mat = src_centered.T @ dst_centered
        try:
            u, _, vt = np.linalg.svd(h_mat)
        except np.linalg.LinAlgError:
            return None

        r_mat = vt.T @ u.T
        if np.linalg.det(r_mat) < 0:
            vt[-1, :] *= -1
            r_mat = vt.T @ u.T

        t_vec = dst_centroid - r_mat @ src_centroid
        if not np.isfinite(r_mat).all() or not np.isfinite(t_vec).all():
            return None

        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = r_mat
        T[:3, 3] = t_vec
        return T

    def _get_scale_offset(self, K_orig, K_new):
        """The pixel scale and offset that take the original image to the cropped one."""
        scale = K_new[0, 0] / K_orig[0, 0]
        offset = K_new[:2, 2] - K_orig[:2, 2] * scale
        return scale, offset

    # ---- Geometry ------------------------------------------------------

    def _radial_depth_to_planar(self, uv_pix, radial_depth, K):
        """Kubric's depth is the distance from the camera center; this converts it to camera z."""
        x = (uv_pix[:, 0] - K[0, 2]) / K[0, 0]
        y = (uv_pix[:, 1] - K[1, 2]) / K[1, 1]
        return radial_depth / np.sqrt(1.0 + x * x + y * y)

    def _prepare_camera_params(self, K_shared, extrinsics_slice, view_indices):
        """Per-frame intrinsics [S, 3, 3] and camera-to-world poses [S, 4, 4] from OpenCV world-to-camera extrinsics."""
        intrinsics_seq = np.tile(K_shared[None, ...], (len(view_indices), 1, 1))  # [S, 3, 3]

        poses_seq = []
        for t in range(len(view_indices)):
            w2c = np.eye(4, dtype=np.float32)
            w2c[:3, :] = extrinsics_slice[t]
            poses_seq.append(np.linalg.inv(w2c))
        poses_seq = np.stack(poses_seq)  # [S, 4, 4]

        return intrinsics_seq, poses_seq

    def _lift_frame_to_camera(self, coords_2d, depths, K):
        """Camera-frame points [P, 3] from pixels [P, 2] and their camera z."""
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        x_c = (coords_2d[:, 0] - cx) * depths / fx
        y_c = (coords_2d[:, 1] - cy) * depths / fy
        return np.stack([x_c, y_c, depths], axis=-1)

    def _cam_to_world(self, local_pts, c2w):
        """Camera-frame points [..., 3] to world, with the camera-to-world pose c2w [4, 4]."""
        R = c2w[:3, :3]
        t = c2w[:3, 3]
        world_pts = local_pts @ R.T + t
        return world_pts
