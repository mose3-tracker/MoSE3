"""
MoSE3 training loss: point tracking, rigidity embedding and explicit SE(3).

GT and predictions are each divided by the mean distance of their point map, and most terms compare
them in each frame's own camera coordinates.
"""
from typing import Dict

import torch
import torch.distributed as dist
import torch.nn as nn

from training.loss.rigidity_loss import RigidityContrastiveLoss, safe_zero_from_tensor
from training.loss.se3_loss import SE3Loss
from training.loss.track_loss import TrackLoss, TrackMetrics, weighted_mean
from mose3.utils.geometry import homogenize_points
from training.utils.geometry import se3_inverse


class MoSE3Loss(nn.Module):
    """
    MoSE3 training loss: the weighted sum of the tracking, visibility, rigidity-embedding and SE(3) terms.

    forward(pred, gt_raw) returns (loss_total, details). details holds each term before its weight, for
    logging. With eval_mode=True (validation) it also holds the 3D tracking metrics (EPE and accuracy
    within 5 / 10 / 20 cm) and, with enable_rigid_emb_auc, the rigidity-embedding AUC.
    """

    def __init__(
        self,
        eval_mode: bool = False,
        # tracking
        use_visibility_loss: bool = True,
        visibility_loss_weight: float = 0.1,
        track_loss_weight: float = 0.0,
        track_2d_loss_weight: float = 1.0,
        track_2d_max_radius: float = 20.0,
        track_z_loss_weight: float = 1.0,
        track_recompose_gt_focal: bool = True,
        # how the 3D error changes across pixels (grad) and across frames (temporal)
        track_grad_loss_weight: float = 1.0,
        track_temporal_loss_weight: float = 2.0,
        # rigidity embedding
        rigid_loss_weight: float = 0.1,
        rigid_contrastive_temp: float = 0.07,
        rigid_contrastive_max_samples: int = 4096,
        rigid_affinity_sigma_r: float = 0.12,
        rigid_affinity_sigma_t: float = 0.06,
        rigid_affinity_tau: float = 5.0,
        track_affinity_loss_weight: float = 0.05,
        track_affinity_sigma: float = 0.005,
        track_affinity_max_samples: int = 4096,
        normalize_by_active_ranks: bool = True,
        # explicit SE(3)
        se3_explicit_loss_weight: float = 1.0,
        anchor_softmax_temp: float = 0.07,
        se3_est_points: int = 4096,
        se3_ref_points: int = 4096,
        se3_horn_eig_min_gap: float = 1e-4,
        se3_horn_eig_jitter: float = 1e-6,
        se3_min_points: int = 8,
        se3_alpha: float = 20.0,
        se3_land_huber_delta: float = 0.1,
        # validation-only rigidity-embedding AUC
        enable_rigid_emb_auc: bool = False,
        emb_metric_rot_tol: float = 0.1,
        emb_metric_trans_tol: float = 0.05,
        emb_metric_pair_points: int = 1024,
        emb_metric_seed: int = 0,
    ):
        super().__init__()
        self.use_visibility_loss = bool(use_visibility_loss)
        self.visibility_loss_weight = float(visibility_loss_weight)
        self.tracking_loss = TrackLoss(
            use_visibility_loss=use_visibility_loss,
            track_2d_max_radius=track_2d_max_radius,
        )
        self.eval_mode = bool(eval_mode)
        self.eval_metrics = TrackMetrics() if self.eval_mode else None
        self.rigid_emb_auc = None
        if self.eval_mode and enable_rigid_emb_auc:
            from training.loss.metrics import RigidityEmbeddingAUC

            self.rigid_emb_auc = RigidityEmbeddingAUC(
                rot_tol=emb_metric_rot_tol,
                trans_tol=emb_metric_trans_tol,
                pair_points=emb_metric_pair_points,
                seed=emb_metric_seed,
            )

        self.track_loss_weight = float(track_loss_weight)
        self.track_2d_loss_weight = float(track_2d_loss_weight)
        self.track_z_loss_weight = float(track_z_loss_weight)
        self.track_recompose_gt_focal = bool(track_recompose_gt_focal)
        if self.track_recompose_gt_focal:
            print('[MoSE3Loss] 3D/SE3 terms recompose tracks with the GT focal; '
                  'the forward still uses the fitted focal.')
        self.track_grad_loss_weight = float(track_grad_loss_weight)
        self.track_temporal_loss_weight = float(track_temporal_loss_weight)
        self.rigid_loss_weight = float(rigid_loss_weight)
        self.track_affinity_loss_weight = float(track_affinity_loss_weight)
        self.track_affinity_sigma = float(track_affinity_sigma)
        self.track_affinity_max_samples = int(track_affinity_max_samples)
        self.normalize_by_active_ranks = bool(normalize_by_active_ranks)
        self.step_active_scale = None  # set by the trainer under gradient accumulation
        self.se3_explicit_loss_weight = float(se3_explicit_loss_weight)

        self.rigid_loss = RigidityContrastiveLoss(
            temp=rigid_contrastive_temp,
            max_samples=rigid_contrastive_max_samples,
            se3_affinity_sigma_r=rigid_affinity_sigma_r,
            se3_affinity_sigma_t=rigid_affinity_sigma_t,
            se3_affinity_tau=rigid_affinity_tau,
        )
        self.se3_loss = SE3Loss(
            softmax_temp=anchor_softmax_temp,
            est_points=se3_est_points,
            ref_points=se3_ref_points,
            horn_eig_min_gap=se3_horn_eig_min_gap,
            horn_eig_jitter=se3_horn_eig_jitter,
            min_points=se3_min_points,
            alpha=se3_alpha,
            land_huber_delta=se3_land_huber_delta,
        )

    # ---- GT preparation --------------------------------------------------

    def _stack_optional(self, gt_raw, key: str, dim: int = 1):
        if key not in gt_raw[0]:
            return None
        vals = [v.get(key) for v in gt_raw]
        if any(v is None or not torch.is_tensor(v) for v in vals):
            return None
        try:
            return torch.stack(vals, dim=dim)
        except Exception:
            return None

    def has_rigid_gt(self, gt_raw) -> bool:
        """True if the clip has object labels and per-object GT motion, which the rigidity and SE(3) losses need."""
        idx = self._stack_optional(gt_raw, "object_idx_map_bg_static")
        if idx is None:
            idx = self._stack_optional(gt_raw, "object_idx_map")
        return all(x is not None for x in (
            idx, self._stack_optional(gt_raw, "object_se3"), self._stack_optional(gt_raw, "object_se3_valid")))

    def _inv_active_frac(self, active: bool, device) -> float:
        """
        Scale so DDP averages the label-only losses over the ranks with labels, not over all ranks.

        May all-reduce, so every rank must call it. ``step_active_scale`` overrides it under gradient accumulation.

        Args:
            active: Whether this rank's clip has object labels.

        Returns:
            ``world_size / n_labeled_ranks``, 0 if no rank has labels, 1 if off or not distributed.
        """
        if not self.normalize_by_active_ranks:
            return 1.0
        if self.step_active_scale is not None:
            return self.step_active_scale
        if not (dist.is_available() and dist.is_initialized()):
            return 1.0
        flag = torch.tensor([1.0 if active else 0.0], device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.SUM)
        n_active = float(flag.item())
        return dist.get_world_size() / n_active if n_active > 0 else 0.0

    def prepare_gt(self, gt_raw, query_frame_idx: int = 0):
        """
        Stack the per-frame GT views into [B, N, ...] tensors, with points and object motions in normalized
        local coordinates: each frame's own camera, divided by the mean distance of the GT point map.
        """
        mask_key = 'train_supervision_mask' if 'train_supervision_mask' in gt_raw[0] else 'frame_valid_mask'
        track_mask = torch.stack([v[mask_key] for v in gt_raw], dim=1).bool()       # [B, N, H, W]
        recon_mask = torch.stack([v["valid_mask"] for v in gt_raw], dim=1).bool()   # [B, N, H, W]
        poses_c2w = torch.stack([v["camera_pose"] for v in gt_raw], dim=1)          # [B, N, 4, 4]
        object_idx_map = self._stack_optional(gt_raw, "object_idx_map")
        object_idx_map_bg_static = self._stack_optional(gt_raw, "object_idx_map_bg_static")
        if object_idx_map_bg_static is None:
            object_idx_map_bg_static = object_idx_map
        se3_world = self._stack_optional(gt_raw, "object_se3")                      # [B, N, M, 4, 4]
        se3_valid = self._stack_optional(gt_raw, "object_se3_valid")                # [B, N, M]

        gt = self._gt_points_to_local(
            track_world=torch.stack([v["world_3d_map"] for v in gt_raw], dim=1),
            track_mask=track_mask,
            recon_world=torch.stack([v["pts3d"] for v in gt_raw], dim=1),
            recon_mask=recon_mask,
            poses_c2w=poses_c2w,
        )
        gt.update(
            recon_valid_masks=recon_mask,
            track_valid_masks=track_mask,
            camera_intrinsics=self._stack_optional(gt_raw, "camera_intrinsics"),
            # None skips the track-affinity loss instead of treating occluded pixels as visible
            track_visibility_maps=self._stack_optional(gt_raw, "visibility_map"),
            inview_mask=torch.stack([v['frame_valid_mask'] for v in gt_raw], dim=1),
            object_idx_map=object_idx_map.long() if object_idx_map is not None else None,
            object_idx_map_bg_static=object_idx_map_bg_static.long() if object_idx_map_bg_static is not None else None,
            # kept in meters (not normalized): the rigidity loss's sigma_t is in meters
            object_se3_world=se3_world,
            object_se3_local=self._gt_object_se3_to_local(
                se3_world, poses_c2w, gt["camera_poses_c2f"], gt["norm_factors"], query_frame_idx),
            query_frame_idx=query_frame_idx,
            object_se3_valid=se3_valid.bool() if se3_valid is not None else None,
        )

        # without visibility GT, training skips the visibility loss and validation counts every point as visible
        if self.use_visibility_loss or self.eval_mode:
            if 'visibility_map' in gt_raw[0]:
                gt['track_visibility_masks'] = torch.stack([v['visibility_map'] for v in gt_raw], dim=1)
            elif self.eval_mode:
                gt['track_visibility_masks'] = torch.stack(
                    [torch.ones_like(v['frame_valid_mask']) for v in gt_raw], dim=1)
        return gt

    def _gt_points_to_local(self, track_world, track_mask, recon_world, recon_mask, poses_c2w):
        """
        Move the GT tracks and point map from world into each frame's camera, divided by the mean distance of
        the valid point map in the first frame's camera. Clips without valid tracks or points are not divided.
        """
        # world -> first frame's camera (cam0)
        w2c0 = se3_inverse(poses_c2w[:, 0])                                         # [B, 4, 4]
        track_cam0 = torch.einsum("bij, bnhwj -> bnhwi", w2c0, homogenize_points(track_world))[..., :3]
        recon_cam0 = torch.einsum("bij, bnhwj -> bnhwi", w2c0, homogenize_points(recon_world))[..., :3]
        poses_c2f = torch.einsum("bij, bnjk -> bnik", w2c0, poses_c2w)              # frame t -> cam0

        # divide by the mean distance
        has_points = (track_mask.sum((-1, -2, -3)) > 0) & (recon_mask.sum((-1, -2, -3)) > 0)
        nf = self._mean_distance(recon_cam0, recon_mask, has_points)                # [B]
        track_cam0 = track_cam0 / nf.view(-1, 1, 1, 1, 1)
        recon_cam0 = recon_cam0 / nf.view(-1, 1, 1, 1, 1)
        poses_c2f[..., :3, 3] /= nf.view(-1, 1, 1)

        # cam0 -> each frame's camera
        poses_f2c = se3_inverse(poses_c2f)
        return dict(
            track_pts_local=torch.einsum("bnij, bnhwj -> bnhwi", poses_f2c, homogenize_points(track_cam0))[..., :3],
            track_pts_world_normalized=track_cam0,
            recon_pts_local=torch.einsum("bnij, bnhwj -> bnhwi", poses_f2c, homogenize_points(recon_cam0))[..., :3],
            camera_poses_c2f=poses_c2f,
            norm_factors=nf,
        )

    @staticmethod
    def _gt_object_se3_to_local(se3_world, poses_c2w, poses_c2f, norm_factors, query_frame_idx: int):
        """
        Move the GT object motions [B, N, M, 4, 4] from world into local coordinates, translations divided by
        the mean distance. Entry [t, m] maps object m from the query frame's camera into frame t's camera.
        """
        if se3_world is None or se3_world.ndim != 5 or se3_world.shape[-2:] != (4, 4):
            return None
        # world motion -> cam0 motion (from the query frame to frame t, both in cam0)
        c2w0 = poses_c2w[:, 0]
        se3_cam0 = se3_inverse(c2w0)[:, None, None] @ se3_world @ c2w0[:, None, None]
        se3_cam0[..., :3, 3] /= norm_factors[:, None, None, None]
        # end in frame t's camera, then start from the query frame's camera instead of cam0
        se3_local = se3_inverse(poses_c2f)[:, :, None] @ se3_cam0
        if query_frame_idx != 0:
            se3_local = se3_local @ se3_inverse(se3_local[:, query_frame_idx:query_frame_idx + 1])
        return se3_local

    @staticmethod
    def _mean_distance(points, mask, clips):
        """Per-clip mean distance [B] of the masked points [B, N, H, W, 3] from the camera; 1 where clips is False."""
        B, N = points.shape[:2]
        nf = torch.ones(B, device=points.device, dtype=points.dtype)
        if clips.any():
            pts = points[clips].clone()
            pts[~mask[clips]] = 0
            nf[clips] = pts.reshape(int(clips.sum()), N, -1, 3).norm(dim=-1).sum((-1, -2)) / (
                mask[clips].float().sum((-1, -2, -3)) + 1e-8
            )
        return nf

    # ---- Prediction normalization ----------------------------------------

    def normalize_pred(self, pred, gt_info):
        """
        Divide the predicted tracks, point map and camera translations by the mean distance of the predicted
        point map from each frame's camera. With track_recompose_gt_focal, the 3D tracks are first rebuilt
        with the GT focal length.
        """
        tracks = pred["tracks_local"]
        if self.track_recompose_gt_focal:
            tracks = self._tracks_3d_from_gt_focal(
                tracks, pred.get("tracks_pix_norm"), gt_info.get("camera_intrinsics"))
        recon_mask = gt_info["recon_valid_masks"]
        nf = self._mean_distance(pred["point_map"], recon_mask, recon_mask.sum((-1, -2, -3)) > 0)
        pred["track_pts_local"] = tracks / nf.view(-1, 1, 1, 1, 1)
        pred["recon_pts_local"] = pred["point_map"] / nf.view(-1, 1, 1, 1, 1)
        poses = pred["camera_poses"].clone()
        poses[..., :3, 3] /= nf.view(-1, 1, 1)
        pred["camera_poses_c2w"] = poses
        return pred

    @staticmethod
    def _tracks_3d_from_gt_focal(tracks, pix_norm, intrinsics):
        """
        Rebuild the predicted 3D tracks [B, N, H, W, 3] from their predicted pixel position and depth with the
        GT focal length, so the 3D, SE(3) and 2D terms share one camera. The model keeps the focal fitted to its
        point map, so inference is unchanged. Returns tracks as is without pix_norm or intrinsics.
        """
        if pix_norm is None or intrinsics is None:
            return tracks
        H, W = tracks.shape[2:4]
        half_diag = 0.5 * (H ** 2 + W ** 2) ** 0.5
        f_gt = torch.stack([intrinsics[..., 0, 0], intrinsics[..., 1, 1]], -1).view(
            intrinsics.shape[0], intrinsics.shape[1], 1, 1, 2)
        z = tracks[..., 2:]
        return torch.cat([pix_norm * half_diag / f_gt * z, z], dim=-1)

    # ---- Surface / temporal derivative terms -----------------------------

    def _track_grad_loss(self, pred, gt, pred_to_gt_scale, query_frame_idx: int):
        """
        Surface term: the predicted tracks should have the same local surface shape as the GT point map.

        Only at the query frame, where each track sits at its own pixel and can be compared with the point map.

        Returns:
            Mean L1 difference between the predicted and GT offsets of adjacent pixels, weighted by 1/depth.
        """
        q = query_frame_idx
        p_q = pred_to_gt_scale.view(-1, 1, 1, 1) * pred["track_pts_local"][:, q]  # [B, H, W, 3]
        g_q = gt["recon_pts_local"][:, q]
        m = (
            gt["recon_valid_masks"][:, q]
            & torch.isfinite(p_q).all(-1)
            & torch.isfinite(g_q).all(-1)
        )
        if not m.any():
            return safe_zero_from_tensor(pred["track_pts_local"])

        # 1/depth weights, depth floored at 0.1 x its mean (as in TrackLoss)
        z = g_q[..., 2].clamp_min(1e-3)
        z = z.clamp_min(0.1 * weighted_mean(z, m, dim=(-2, -1), keepdim=True))
        w = (1.0 / (z + 1e-6)).float()

        r = (p_q - g_q).float()
        dx = (r[:, :, 1:] - r[:, :, :-1]).abs().mean(-1)
        dy = (r[:, 1:, :] - r[:, :-1, :]).abs().mean(-1)
        mx = (m[:, :, 1:] & m[:, :, :-1]).float()
        my = (m[:, 1:, :] & m[:, :-1, :]).float()

        num = (w[:, :, :-1] * dx * mx).sum() + (w[:, :-1, :] * dy * my).sum()
        return num / (mx.sum() + my.sum()).clamp_min(1e-6)

    def _track_temporal_loss(self, pred, gt, pred_to_gt_scale, query_frame_idx: int):
        """
        Temporal term: the predicted tracks should move from frame to frame like the GT tracks.

        Both are first moved into the query frame's camera, the prediction with the predicted camera poses
        and the GT with the GT poses.

        Returns:
            Mean L1 difference between the predicted and GT frame-to-frame motion, weighted by 1/depth.
        """
        q = query_frame_idx
        c2w = pred["camera_poses_c2w"]                                        # [B, N, 4, 4]
        rel_p = torch.einsum("bij, bnjk -> bnik", se3_inverse(c2w[:, q]), c2w)
        # scaling after the transform scales both the tracks and the camera translation
        p_w = pred_to_gt_scale.view(-1, 1, 1, 1, 1) * torch.einsum(
            "bnij, bnhwj -> bnhwi", rel_p, homogenize_points(pred["track_pts_local"])
        )[..., :3]  # in the query frame's camera

        c2f = gt["camera_poses_c2f"]                                          # frame t -> cam0
        rel_g = torch.einsum("bij, bnjk -> bnik", se3_inverse(c2f[:, q]), c2f)
        g_w = torch.einsum(
            "bnij, bnhwj -> bnhwi", rel_g, homogenize_points(gt["track_pts_local"])
        )[..., :3]  # in the query frame's camera

        m = (
            gt["track_valid_masks"]
            & torch.isfinite(p_w).all(-1)
            & torch.isfinite(g_w).all(-1)
        )
        m2 = (m[:, 1:] & m[:, :-1]).float()
        if m2.sum() == 0:
            return safe_zero_from_tensor(pred["track_pts_local"])

        z = gt["track_pts_local"][..., 2].abs().clamp_min(1e-3)
        z = z.clamp_min(0.1 * weighted_mean(z, m, dim=(-2, -1), keepdim=True))
        w = (1.0 / (z + 1e-6)).float()

        e = p_w.float() - g_w.float()
        dt = (e[:, 1:] - e[:, :-1]).abs().mean(-1)
        return (w[:, :-1] * dt * m2).sum() / m2.sum().clamp_min(1e-6)

    # ---- Loss terms -------------------------------------------------------

    def _tracking_losses(self, pred, gt, query_frame_idx: int):
        """
        The tracking terms, and the per-clip scale [B] that aligns the predicted to the GT point map.

        TrackLoss (3D, depth, 2D, visibility) is skipped, with scale 1, if the 3D, depth and 2D weights are all 0.
        The surface and temporal terms are computed if their weight is above 0, and always in validation.
        """
        zero = safe_zero_from_tensor(pred["track_pts_local"])
        if self.track_loss_weight > 0 or self.track_2d_loss_weight > 0 or self.track_z_loss_weight > 0:
            details, scale = self.tracking_loss(pred, gt)
        else:
            scale = torch.ones(pred["track_pts_local"].shape[0], device=zero.device, dtype=zero.dtype)
            details = {"loss_track_3d": zero, "loss_vis": zero, "pred_to_gt_scale_mean": scale.mean()}
        details["loss_track_grad"] = zero
        details["loss_track_temporal"] = zero
        if self.track_grad_loss_weight > 0 or self.eval_mode:
            details["loss_track_grad"] = self._track_grad_loss(pred, gt, scale, query_frame_idx)
        if self.track_temporal_loss_weight > 0 or self.eval_mode:
            details["loss_track_temporal"] = self._track_temporal_loss(pred, gt, scale, query_frame_idx)
        return details, scale

    def _rigidity_contrastive_loss(self, pred, gt):
        """SE(3) affinity loss: a KL loss that makes embedding similarity match how alike the GT object motions are."""
        return self.rigid_loss(
            pred["rigidity_emb"],
            object_idx_map=gt["object_idx_map_bg_static"],
            object_se3=gt["object_se3_world"],
            object_se3_valid=gt["object_se3_valid"],
        )

    def _track_affinity_loss(self, pred, gt, query_frame_idx: int):
        """Tracking affinity loss: the same KL loss, with how rigidly the GT tracks move together as the target."""
        return self.rigid_loss.track_affinity_loss(
            rigid_emb=pred["rigidity_emb"],
            traj=gt["track_pts_world_normalized"],
            valid=gt["track_valid_masks"],
            visibility=gt["track_visibility_maps"],
            track_local=gt["track_pts_local"],
            intrinsics=gt["camera_intrinsics"],
            query_frame_idx=query_frame_idx,
            sigma=self.track_affinity_sigma,
            max_samples=self.track_affinity_max_samples,
        )

    def _explicit_se3_loss(self, pred, gt, pred_to_gt_scale, query_frame_idx: int):
        """SE(3) loss of the rigid motions fitted to the scale-aligned predicted tracks; returns (loss, stats)."""
        return self.se3_loss(
            pred_tracks_local=pred_to_gt_scale.view(-1, 1, 1, 1, 1) * pred["track_pts_local"],
            rigid_emb=pred["rigidity_emb"],
            track_mask=gt["track_valid_masks"],
            object_idx_map=gt["object_idx_map"],
            gt_object_se3_local=gt["object_se3_local"],
            gt_object_se3_valid=gt["object_se3_valid"],
            query_frame_idx=query_frame_idx,
        )

    # ---- Forward ---------------------------------------------------------

    def forward(self, pred: Dict, gt_raw):
        query_frame_idx = int(pred.get("query_frame_idx", 0))
        gt = self.prepare_gt(gt_raw, query_frame_idx=query_frame_idx)
        pred = self.normalize_pred(pred, gt)
        zero = safe_zero_from_tensor(pred["track_pts_local"])
        total = zero

        # tracking: 3D, depth, 2D, visibility, surface and temporal terms
        details, pred_to_gt_scale = self._tracking_losses(pred, gt, query_frame_idx)
        for key, weight in (("loss_vis", self.visibility_loss_weight),
                            ("loss_track_3d", self.track_loss_weight),
                            ("loss_track_2d", self.track_2d_loss_weight),
                            ("loss_track_z", self.track_z_loss_weight),
                            ("loss_track_grad", self.track_grad_loss_weight),
                            ("loss_track_temporal", self.track_temporal_loss_weight)):
            if weight > 0:
                total = total + weight * details[key]

        # object labels, for the rigidity and SE(3) terms; every rank must make this call (it may all-reduce)
        has_labels = all(gt[k] is not None for k in (
            "object_idx_map_bg_static", "object_se3_world", "object_se3_valid"))
        inv_active_frac = self._inv_active_frac(has_labels, zero.device)

        # rigidity embedding, from the GT object motions
        loss_rigid = zero
        if self.rigid_loss_weight > 0 and has_labels:
            loss_rigid = self._rigidity_contrastive_loss(pred, gt)
            total = total + self.rigid_loss_weight * inv_active_frac * loss_rigid
        # same scale in the log, so the mean over ranks covers labeled clips only
        details["loss_rigid"] = loss_rigid * inv_active_frac

        # rigidity embedding, from the GT tracks
        details["loss_track_affinity"] = zero
        if (self.track_affinity_loss_weight > 0
                and gt["track_visibility_maps"] is not None and gt["camera_intrinsics"] is not None):
            details["loss_track_affinity"] = self._track_affinity_loss(pred, gt, query_frame_idx)
            total = total + self.track_affinity_loss_weight * details["loss_track_affinity"]

        # explicit SE(3)
        details["loss_se3_explicit"] = zero
        if self.se3_explicit_loss_weight > 0:
            loss_se3, se3_stats = self._explicit_se3_loss(pred, gt, pred_to_gt_scale, query_frame_idx)
            details.update(se3_stats)
            total = total + self.se3_explicit_loss_weight * inv_active_frac * loss_se3
            details["loss_se3_explicit"] = loss_se3 * inv_active_frac

        # zero-valued terms: DDP hangs if a head gets no gradient on some rank (e.g. a clip without labels)
        total = total + safe_zero_from_tensor(pred["rigidity_emb"])
        total = total + safe_zero_from_tensor(pred["visibility_logits"])
        details["loss_total"] = total

        if self.eval_mode:
            details.update(self.eval_metrics(pred, gt))
            if self.rigid_emb_auc is not None:
                details.update(self.rigid_emb_auc(pred["rigidity_emb"], gt))
        return total, details
