"""Point-tracking loss (3D, depth, 2D, visibility) and the validation EPE / accuracy metrics."""
from typing import Dict, List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from mose3.utils.geometry import homogenize_points
from training.utils.alignment import align_points_scale


# From MoGe (MIT); see licenses/LICENSE-MoGe
def weighted_mean(x: torch.Tensor, w: torch.Tensor = None, dim: Union[int, torch.Size] = None, keepdim: bool = False, eps: float = 1e-7) -> torch.Tensor:
    if w is None:
        return x.mean(dim=dim, keepdim=keepdim)
    else:
        w = w.to(x.dtype)
        return (x * w).mean(dim=dim, keepdim=keepdim) / w.mean(dim=dim, keepdim=keepdim).add(eps)



class TrackLoss(nn.Module):
    """
    Point-tracking losses. For the 3D and depth losses, the predicted tracks are first scaled to the GT, with
    one scale per clip fitted between the predicted and GT point maps.

    forward returns (details, scale):
        details: The losses loss_track_2d, loss_track_z, loss_vis and loss_track_3d (only logged by default,
            its weight is 0), and values for logging (track_2d_median, track_2d_px, pred_to_gt_scale_mean).
        scale: The fitted scale of each clip [B].
    """

    def __init__(
        self,
        use_visibility_loss: bool = False,
        track_2d_max_radius: float = 20.0,
    ):
        super().__init__()
        self.use_visibility_loss = bool(use_visibility_loss)
        self.track_2d_max_radius = float(track_2d_max_radius)
        self.local_align_res = 4096
        self.criterion = nn.L1Loss(reduction='none')

    def _resample_valid_points(self, pts, mask, target_size=4096):
        """Each clip's valid points, resampled to target_size by repeating or skipping (for the scale fit)."""
        B, N, H, W, C = pts.shape
        output = []
        
        for i in range(B):
            valid_pts = pts[i][mask[i]]

            if valid_pts.shape[0] > 0:
                valid_pts = valid_pts.permute(1, 0).unsqueeze(0)  # [1, 3, N1]
                # NOTE: It is important to use nearest interpolate. Linear interpolate will lead to unstable result!
                valid_pts = F.interpolate(valid_pts, size=target_size, mode='nearest')  # [1, 3, target_size]
                valid_pts = valid_pts.squeeze(0).permute(1, 0)  # [target_size, 3]
            else:
                valid_pts = torch.ones((target_size, C), device=pts.device, dtype=pts.dtype)

            output.append(valid_pts)

        return torch.stack(output, dim=0)

    def forward(self, pred, gt):
        p_pts = pred['track_pts_local']             # [B, N, H, W, 3]
        g_pts = gt['track_pts_local']
        track_masks = gt['track_valid_masks']       # [B, N, H, W]
        recon_masks = gt['recon_valid_masks']
        B = p_pts.shape[0]

        if not track_masks.any() or not recon_masks.any():
            print("Warning: No valid points in batch for Tracking Loss.")
            dummy_loss = p_pts.nan_to_num(0.0).sum() * 0.0
            # same keys as below: the trainer gathers each key over all ranks and hangs if one is missing
            details = {
                "loss_track_3d": dummy_loss,
                "loss_vis": dummy_loss,
                "loss_track_z": dummy_loss,
                "loss_track_2d": dummy_loss,
                "track_2d_median": dummy_loss.detach(),
                "track_2d_px": dummy_loss.detach(),
                "pred_to_gt_scale_mean": torch.tensor(1.0, device=p_pts.device),
            }
            return details, torch.ones(B, device=p_pts.device)

        track_weights, pointmap_weights = self._inverse_depth_weights(
            g_pts, track_masks, gt['recon_pts_local'], recon_masks)
        scale = self._fit_pred_to_gt_scale(
            pred['recon_pts_local'], gt['recon_pts_local'], recon_masks, pointmap_weights, dtype=p_pts.dtype)
        aligned = scale.view(B, 1, 1, 1, 1) * p_pts

        loss_3d, loss_z = self._track_3d_l1_loss(aligned, g_pts, track_masks, track_weights)
        loss_vis = self._visibility_bce_loss(pred.get("visibility_logits"), gt)
        if loss_vis is None:  # no visibility GT: a zero that stays in the graph
            loss_vis = aligned.nan_to_num(0.0).sum() * 0.0
        loss_2d, loss_2d_median, loss_2d_px = self._track_2d_l1_loss(
            pred.get("tracks_pix_norm"), p_pts, g_pts, track_masks, gt.get("camera_intrinsics"))

        details = {
            "loss_track_3d": loss_3d,
            "loss_vis": loss_vis,
            "loss_track_z": loss_z,
            "loss_track_2d": loss_2d,
            "track_2d_median": loss_2d_median,
            "track_2d_px": loss_2d_px,
            "pred_to_gt_scale_mean": scale.detach().mean(),
        }
        return details, scale

    @staticmethod
    def _inverse_depth_weights(g_pts, track_masks, g_pointmap, pointmap_masks):
        """
        1/depth weights for the GT tracks and for the GT point map. Depth is floored at 0.1 x each frame's
        mean depth, so near points cannot dominate.
        """
        z_gt = g_pts[..., 2]
        # |z|, so points behind the camera do not all get the largest weight
        z_gt_safe = z_gt.abs().clamp_min(1e-3)
        # mean depth of the points in front of the camera
        track_masks_pos = track_masks & (z_gt > 0)
        mask_for_weights = track_masks_pos if track_masks_pos.any() else track_masks
        weights_mean = weighted_mean(z_gt_safe, mask_for_weights, dim=(-2, -1), keepdim=True)
        track_weights = 1.0 / (z_gt_safe.clamp_min(0.1 * weights_mean) + 1e-6)

        z_map = g_pointmap[..., 2]
        z_map_safe = z_map.clamp_min(1e-3)
        map_masks_pos = pointmap_masks & (z_map > 0)
        map_mask_for_weights = map_masks_pos if map_masks_pos.any() else pointmap_masks
        z_map_floored = z_map_safe.clamp_min(
            0.1 * weighted_mean(z_map_safe, map_mask_for_weights, dim=(-2, -1), keepdim=True))
        pointmap_weights = 1.0 / (z_map_floored + 1e-6)
        return track_weights, pointmap_weights

    @torch.no_grad()
    def _fit_pred_to_gt_scale(self, p_pointmap, g_pointmap, pointmap_masks, pointmap_weights, dtype):
        """
        Per clip, the scale that best maps the predicted point map onto the GT (1/depth weighted), clamped
        to [0.1, 5]. 1 for a clip without a valid point map. No gradient.
        """
        B, N, H, W, _ = p_pointmap.shape
        valid_clip = pointmap_masks.view(B, -1).any(dim=1)
        scale = torch.ones(B, device=p_pointmap.device, dtype=dtype)
        if not valid_clip.any():
            return scale

        # each clip's valid points, resampled to local_align_res points so the fit runs batched
        idx = valid_clip.nonzero(as_tuple=True)[0]
        masks = pointmap_masks[idx].reshape(-1, N, H, W)
        xyz_pred = self._resample_valid_points(
            p_pointmap[idx].reshape(-1, N, H, W, 3), masks, target_size=self.local_align_res).contiguous()
        xyz_gt = self._resample_valid_points(
            g_pointmap[idx].reshape(-1, N, H, W, 3), masks, target_size=self.local_align_res).contiguous()
        xyz_weights = self._resample_valid_points(
            pointmap_weights[idx][..., None].reshape(-1, N, H, W, 1), masks,
            target_size=self.local_align_res).contiguous()[:, :, 0]
        fitted = align_points_scale(xyz_pred, xyz_gt, xyz_weights)
        scale[idx] = torch.abs(fitted).nan_to_num(nan=1.0).clamp(0.1, 5.0)
        return scale

    def _track_3d_l1_loss(self, aligned, g_pts, track_masks, track_weights):
        """
        1/depth-weighted L1 between the scaled predicted and GT 3D tracks, and its depth channel alone
        (so 2D position and depth can be weighted separately). Non-finite points are left out.
        """
        finite_pts = (
            torch.isfinite(aligned).all(dim=-1)
            & torch.isfinite(g_pts).all(dim=-1)
            & torch.isfinite(track_weights)
        )
        mask = track_masks & finite_pts
        if not mask.any():
            return aligned.nan_to_num(0.0).sum() * 0.0, aligned.nan_to_num(0.0).sum() * 0.0
        per_pt = self.criterion(aligned[mask].float(), g_pts[mask].float()) * track_weights[mask].float()[..., None]
        return per_pt.mean(), per_pt[..., 2].mean()

    def _visibility_bce_loss(self, visibility_logits, gt):
        """Binary cross-entropy of the visibility logits on valid tracks. None without visibility GT."""
        if not (self.use_visibility_loss and visibility_logits is not None
                and gt.get("track_visibility_masks") is not None):
            return None
        loss_vis = visibility_logits.nan_to_num(0.0).sum() * 0.0
        logits = visibility_logits.float()
        targets = gt["track_visibility_masks"].float()
        mask = gt["track_valid_masks"].bool() & torch.isfinite(logits)
        if mask.any():
            loss_vis = F.binary_cross_entropy_with_logits(logits[mask], targets[mask])
        return loss_vis

    def _track_2d_l1_loss(self, pix_norm, p_pts, g_pts, track_masks, K):
        """
        L1 between the predicted 2D track positions and the GT tracks projected into the image.

        Returns:
            The loss, and for logging its median and its value in pixels. All 0 without pix_norm or intrinsics.
        """
        B, N, H, W, _ = g_pts.shape
        half_diag = 0.5 * (H ** 2 + W ** 2) ** 0.5
        loss_2d = p_pts.nan_to_num(0.0).sum() * 0.0
        loss_2d_median = torch.zeros((), device=p_pts.device, dtype=p_pts.dtype)
        loss_2d_px = torch.zeros((), device=p_pts.device, dtype=p_pts.dtype)
        if pix_norm is None or K is None:
            return loss_2d, loss_2d_median, loss_2d_px

        # GT (fx, fy) of the post-crop camera, in half-diagonal units to match pix_norm
        f_gt = torch.stack([K[..., 0, 0], K[..., 1, 1]], dim=-1).view(B, N, 1, 1, 2) / half_diag
        pix_gt_norm = (g_pts[..., :2] / g_pts[..., 2:]) * f_gt
        # keeps off-screen and behind-camera points; the radius drops only the extreme values from z near 0
        mask = (
            track_masks
            & (pix_gt_norm.norm(dim=-1) < self.track_2d_max_radius)
            & torch.isfinite(pix_gt_norm).all(dim=-1)
            & torch.isfinite(pix_norm).all(dim=-1)
        )
        if mask.any():
            per_pt = self.criterion(pix_norm[mask].float(), pix_gt_norm[mask].float())
            loss_2d = per_pt.mean()
            loss_2d_median = per_pt.detach().median()
            loss_2d_px = loss_2d.detach() * half_diag
        return loss_2d, loss_2d_median, loss_2d_px

class TrackMetrics(nn.Module):
    """EPE (m) and accuracy at thresholds of tracks lifted by the predicted poses, after a Sim(3) fit to the GT."""

    def __init__(
        self,
        thresholds: List[float] = [0.05, 0.1, 0.2],
        max_points_sim3: int = 16384,
    ):
        super().__init__()
        self.thresholds = thresholds
        self.max_points_sim3 = max_points_sim3

    def _estimate_sim3(self, src: torch.Tensor, tgt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Estimate y ~= s * R * x + t from paired points x=src, y=tgt (Umeyama)."""
        n = src.shape[0]
        if n < 3:
            s = torch.tensor(1.0, device=src.device, dtype=src.dtype)
            r_mat = torch.eye(3, device=src.device, dtype=src.dtype)
            t_vec = torch.zeros(3, device=src.device, dtype=src.dtype)
            return s, r_mat, t_vec

        src_mean = src.mean(dim=0)
        tgt_mean = tgt.mean(dim=0)
        src_centered = src - src_mean
        tgt_centered = tgt - tgt_mean

        # rotation from the SVD of the cross-covariance; d_mat flips one axis if needed, so R is not a reflection
        cov = src_centered.T @ tgt_centered / float(n)
        u_mat, s_vals, v_h = torch.linalg.svd(cov)
        v_mat = v_h.transpose(-2, -1)

        d_mat = torch.eye(3, device=src.device, dtype=src.dtype)
        if torch.det(v_mat @ u_mat.transpose(-2, -1)) < 0:
            d_mat[-1, -1] = -1.0

        r_mat = v_mat @ d_mat @ u_mat.transpose(-2, -1)

        # scale, then translation
        var_src = (src_centered * src_centered).sum() / float(n)
        scale = (s_vals * torch.diagonal(d_mat)).sum() / var_src.clamp_min(1e-12)
        scale = torch.clamp(scale, min=1e-8)
        t_vec = tgt_mean - scale * (r_mat @ src_mean)
        return scale, r_mat, t_vec

    @torch.no_grad()
    def forward(self, pred: Dict, gt_info: Dict) -> Dict[str, float]:
        B, N, H, W, _ = pred['track_pts_local'].shape
        masks = gt_info['inview_mask'].bool()
        poses_c2w_pred = pred['camera_poses_c2w']
        meters_per_unit = gt_info['norm_factors'].view(B, 1, 1, 1, 1)

        # predicted tracks into pi3's world frame, with the predicted poses
        p_local_norm = pred['track_pts_local']
        p_lifted = torch.einsum(
            'bnij, bnhwj -> bnhwi',
            poses_c2w_pred,
            homogenize_points(p_local_norm),
        )[..., :3]

        # per clip, Sim(3)-align them to the GT tracks (first camera, normalized) on up to max_points_sim3 points
        g_cam0_norm = gt_info['track_pts_world_normalized']
        p_cam0_sim3 = p_lifted.clone()
        for b in range(B):
            valid_b = masks[b]
            valid_b = valid_b & torch.isfinite(g_cam0_norm[b]).all(dim=-1) & torch.isfinite(p_lifted[b]).all(dim=-1)
            if not valid_b.any():
                continue

            src = p_lifted[b][valid_b]
            tgt = g_cam0_norm[b][valid_b]
            if src.shape[0] > self.max_points_sim3:
                step = max(1, src.shape[0] // self.max_points_sim3)
                idx = torch.arange(0, src.shape[0], step, device=src.device)[: self.max_points_sim3]
                src = src[idx]
                tgt = tgt[idx]

            scale, r_mat, t_vec = self._estimate_sim3(src, tgt)
            pred_flat = p_lifted[b].reshape(-1, 3)
            pred_aligned = scale * (pred_flat @ r_mat.transpose(-2, -1)) + t_vec
            p_cam0_sim3[b] = pred_aligned.reshape_as(p_lifted[b])

        # error in meters: norm_factors undo the GT normalization
        dist_metric = torch.norm((p_cam0_sim3 - g_cam0_norm) * meters_per_unit, dim=-1)
        robust_mask = masks & torch.isfinite(dist_metric)
        valid_dist = dist_metric[robust_mask]

        results = {"epe": 0.0} | {f"acc_{t}m": 0.0 for t in self.thresholds}
        if valid_dist.numel() > 0:
            results["epe"] = valid_dist.mean().item()
            for th in self.thresholds:
                results[f"acc_{th}m"] = (valid_dist < th).float().mean().item()
        return results
