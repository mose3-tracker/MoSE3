"""Explicit SE(3) loss: rigid motions fitted to the predicted tracks, compared with the GT object motions."""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mose3.utils.se3_fit import solve_rotation_horn, weighted_centroids
from training.loss.rigidity_loss import safe_zero_from_tensor


def _gt_se3_per_anchor(
    obj_idx: torch.Tensor,         # [P] long, -1 == invalid
    se3_t: torch.Tensor,           # [M, 4, 4]
    se3_valid_t: torch.Tensor,     # [M]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GT motion of the object each anchor belongs to.

    Returns:
        R, t: Rotation [P, 3, 3] and translation [P, 3]; identity and 0 where ok is False.
        ok: False for anchors without an object, or whose object has no valid GT motion [P].
    """
    P = obj_idx.shape[0]
    R = torch.eye(3, device=obj_idx.device, dtype=se3_t.dtype).unsqueeze(0).expand(P, -1, -1).clone()
    t = torch.zeros(P, 3, device=obj_idx.device, dtype=se3_t.dtype)
    ok = torch.zeros(P, dtype=torch.bool, device=obj_idx.device)

    has_obj = obj_idx >= 0
    if not has_obj.any():
        return R, t, ok

    # -1 (no object) is clamped to a valid index here and masked out by has_obj
    safe_idx = obj_idx.clamp_min(0)
    per_point_valid = se3_valid_t.bool()[safe_idx] & has_obj

    if per_point_valid.any():
        sel = safe_idx[per_point_valid]
        R[per_point_valid] = se3_t[sel, :3, :3]
        t[per_point_valid] = se3_t[sel, :3, 3]
        ok[per_point_valid] = True
    return R, t, ok


class SE3Loss(nn.Module):
    """
    Explicit SE(3) loss: the rigid motion fitted to the predicted tracks should match the GT object motion.

    For each anchor pixel and each frame t:

    - Fit: the rigid motion (weighted Horn fit) that best moves the predicted tracks of the reference pixels
      from the query frame to t. Pixels with an embedding similar to the anchor's count more.
    - Loss: rotation error (radians) + alpha * Huber(landing error), against the GT motion of the anchor's object.
    - Landing error: take the weighted center c of the reference points at the query frame. The fit moves c to
      one position at frame t, the GT motion to another. The error is the distance between these two positions.
    """

    # per-fit metrics, logged as se3_<key>
    METRIC_KEYS = ("rot_err_deg", "trans_err", "land_err", "land_huber")

    def __init__(
        self,
        softmax_temp: float = 0.07,
        est_points: int = 4096,
        ref_points: int = 4096,
        horn_eig_min_gap: float = 1e-4,
        horn_eig_jitter: float = 1e-6,
        min_points: int = 8,
        alpha: float = 20.0,
        land_huber_delta: float = 0.1,
    ):
        super().__init__()
        self.softmax_temp = float(softmax_temp)
        self.est_points = int(est_points)
        self.ref_points = int(ref_points)
        self._min_points = int(min_points)
        if self._min_points < 3:
            raise ValueError("min_points must be at least 3")
        self.horn_eig_min_gap = float(horn_eig_min_gap)
        self.horn_eig_jitter = float(horn_eig_jitter)
        self.alpha = float(alpha)
        self.land_huber_delta = float(land_huber_delta)

    def forward(
        self,
        pred_tracks_local: torch.Tensor,    # [B, N, H, W, 3]
        rigid_emb: torch.Tensor,            # [B, N, H, W, D]
        track_mask: torch.Tensor,           # [B, N, H, W]
        object_idx_map: Optional[torch.Tensor] = None,      # [B, N, H, W] long
        gt_object_se3_local: Optional[torch.Tensor] = None,  # [B, N, M, 4, 4]
        gt_object_se3_valid: Optional[torch.Tensor] = None,  # [B, N, M]
        query_frame_idx: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """The loss averaged over all fits (every anchor and frame), and the averages of the logged metrics."""
        base = safe_zero_from_tensor(pred_tracks_local)
        loss_sum, n_fits = base, 0
        metric_sums = dict.fromkeys(self.METRIC_KEYS, 0.0)

        has_gt = (
            object_idx_map is not None
            and gt_object_se3_local is not None
            and gt_object_se3_valid is not None
        )
        B, N = track_mask.shape[:2]
        q = query_frame_idx
        # per clip; without GT motions there is nothing to compare the fits to
        for b in range(B if has_gt else 0):
            # anchors, reference pixels and fit weights, all from the query frame
            sampled = self._sample_anchors_and_fit_weights(track_mask[b, q], rigid_emb[b, q])
            if sampled is None:
                continue
            anchor_idx, ref_idx, weights = sampled
            src_ref = pred_tracks_local[b, q].reshape(-1, 3)[ref_idx]    # [N_ref, 3]

            # per frame t: fit one SE(3) per anchor from the query frame to t, and score it against the GT
            for t in range(N):
                if t == q:
                    continue
                # anchors untracked at t are masked out of the loss instead of redrawn
                anchor_ok = track_mask[b, t].reshape(-1)[anchor_idx]
                if int(anchor_ok.sum()) < self._min_points + 1:
                    continue
                dst_ref = pred_tracks_local[b, t].reshape(-1, 3)[ref_idx]    # [N_ref, 3]
                R, tr, ok, src_mean, dst_mean = self._weighted_horn_fit(src_ref, dst_ref, weights)
                ok = ok & anchor_ok
                if not ok.any():
                    continue

                fit = self._se3_fit_loss(
                    R, tr, ok, anchor_idx, object_idx_map[b, q],
                    gt_object_se3_local[b, t], gt_object_se3_valid[b, t], src_mean, dst_mean,
                )
                loss_sum = loss_sum + fit["loss_sum"]
                n_fits += fit["n_fits"]
                for k in self.METRIC_KEYS:
                    metric_sums[k] += fit[k]

        # mean over every (anchor, frame) fit
        loss = loss_sum / n_fits if n_fits > 0 else base
        dev = pred_tracks_local.device
        stats = {f"se3_{k}": torch.tensor(s / max(n_fits, 1), device=dev) for k, s in metric_sums.items()}
        return loss, stats

    def _sample_anchors_and_fit_weights(self, track_mask_q: torch.Tensor, rigid_emb_q: torch.Tensor):
        """
        Pick the pixels for the rigid fits, once per clip, at the query frame.

        Returns:
            anchor_idx: Pixels that get a fit, evenly spread over the pixels with GT tracks [N_anchor].
            ref_idx: Pixels the fits are computed from [N_ref].
            weights: Weight of each reference pixel for each anchor [N_anchor, N_ref].
            None instead of all three if there are too few anchors.
        """
        q_valid = track_mask_q.reshape(-1)
        anchor_idx = self._evenly_subsample(q_valid.nonzero(as_tuple=False).squeeze(-1), self.est_points)
        if anchor_idx.numel() < self._min_points + 1:
            return None
        # every pixel has a predicted track, so reference pixels can come from the whole image
        pool = torch.arange(q_valid.numel(), device=anchor_idx.device)
        ref_idx = self._sample_reference_pixels(est_idx=anchor_idx, pool=pool, device=anchor_idx.device)
        weights = self._fit_weights_from_embedding(anchor_idx, ref_idx, rigid_emb_q)
        return anchor_idx, ref_idx, weights

    def _fit_weights_from_embedding(
        self,
        anchor_idx: torch.Tensor,
        ref_idx: torch.Tensor,
        rigid_emb_q: torch.Tensor,
    ) -> torch.Tensor:
        """
        How much each reference pixel counts in each anchor's rigid fit: the more similar its rigidity
        embedding is to the anchor's, the higher its weight.

        - Weights: softmax(cosine similarity / softmax_temp) over the reference pixels, at the query frame.
        - An anchor gives no weight to its own pixel.
        - An anchor with no usable reference pixels gets all zeros, and _weighted_horn_fit then skips it.

        Returns:
            Weights [N_anchor, N_ref], each row summing to 1.
        """
        flat_emb = rigid_emb_q.reshape(-1, rigid_emb_q.shape[-1])
        anchor_feat = F.normalize(flat_emb[anchor_idx], dim=-1, eps=1e-6)      # [N_anchor, D]
        ref_feat = F.normalize(flat_emb[ref_idx], dim=-1, eps=1e-6)            # [N_ref, D]
        logits = (anchor_feat @ ref_feat.T) / max(self.softmax_temp, 1e-6)
        # an anchor's similarity to itself is 1, which would take most of the weight
        logits = logits.masked_fill(anchor_idx[:, None] == ref_idx[None, :], -torch.inf)
        # manual softmax, so a fully masked row gives zeros instead of NaN
        row_max = logits.amax(dim=-1, keepdim=True).detach()
        row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
        w = torch.exp(logits - row_max)
        return w / (w.sum(dim=-1, keepdim=True) + 1e-8)

    def _evenly_subsample(self, idx: torch.Tensor, max_points: int) -> torch.Tensor:
        """At most max_points entries of idx, evenly spaced."""
        if max_points <= 0 or idx.numel() <= max_points:
            return idx
        sel = torch.linspace(0, idx.numel() - 1, max_points, device=idx.device).long()
        return idx[sel]

    def _sample_reference_pixels(
        self,
        est_idx: torch.Tensor,
        pool: torch.Tensor,
        device,
    ) -> torch.Tensor:
        """The reference pixels [N_ref]: all anchors, plus random pixels from pool up to ref_points."""
        N_est = est_idx.numel()
        P = int(pool.numel())
        N_ref = int(self.ref_points) if self.ref_points > 0 else P
        N_ref = min(N_ref, P)

        assert N_ref >= N_est, (
            f"the reference set holds every anchor, so ref_points ({N_ref}) must be >= est_points ({N_est})"
        )
        n_extra = N_ref - N_est
        if n_extra > 0:
            # add up to n_extra random pixels from the pool that are not anchors
            mask = torch.ones(P, dtype=torch.bool, device=device)
            positions = torch.searchsorted(pool, est_idx)
            in_pool = (positions < P) & (pool[positions.clamp(max=P - 1)] == est_idx)
            mask[positions[in_pool]] = False
            remaining = pool[mask]
            n_take = min(n_extra, int(remaining.numel()))
            if n_take > 0:
                sel = torch.randperm(remaining.numel(), device=device)[:n_take]
                return torch.cat([est_idx, remaining[sel]], dim=0)
        return est_idx

    def _weighted_horn_fit(
        self, src: torch.Tensor, dst: torch.Tensor, weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        For each anchor, the rigid motion that best moves the reference points from src to dst.

        All anchors use the same reference points, each with its own weights. A fit is invalid if too few
        points have weight or the best rotation is not unique.

        Args:
            src, dst: Reference points [N_ref, 3] at the query frame and at frame t.
            weights: Weight of each reference point for each anchor [N_anchor, N_ref].

        Returns:
            R, t: Rotation [N_anchor, 3, 3] and translation [N_anchor, 3]; identity and 0 where invalid.
            ok: True where the fit is valid [N_anchor].
            src_mean, dst_mean: Weighted center of src and of dst for each anchor [N_anchor, 3].
        """
        assert weights.ndim == 2, f"weights must be [N_est, N_ref]; got {tuple(weights.shape)}"
        assert src.shape == dst.shape, f"src/dst shape mismatch: {tuple(src.shape)} vs {tuple(dst.shape)}"
        Q, N_ref = weights.shape

        orig_dtype = src.dtype
        R = torch.eye(3, device=src.device, dtype=orig_dtype).unsqueeze(0).expand(Q, -1, -1).clone()
        t = torch.zeros(Q, 3, device=src.device, dtype=orig_dtype)
        ok = torch.zeros(Q, dtype=torch.bool, device=src.device)
        # always float32: bf16 would round the landing error to ~0.4% of the depth
        sc = torch.zeros(Q, 3, device=src.device, dtype=torch.float32)
        dc = torch.zeros(Q, 3, device=src.device, dtype=torch.float32)

        if N_ref < self._min_points + 1:
            return R, t, ok, sc, dc

        # only fit anchors where at least min_points reference points have a meaningful weight
        w_sum = weights.sum(dim=-1)
        eff_thresh = weights.max(dim=-1).values.unsqueeze(-1) * 1e-3
        eff_count = (weights > eff_thresh).sum(dim=-1)
        cand = (w_sum > 1e-8) & (eff_count >= self._min_points)
        if not cand.any():
            return R, t, ok, sc, dc

        cand_idx = cand.nonzero(as_tuple=False).squeeze(-1)
        w_norm = (weights[cand] / (w_sum[cand, None] + 1e-8)).float()
        src_f = src.float()                   # [N_ref, 3]
        dst_f = dst.float()

        # weighted centers and covariance, then the rotation (Horn's method)
        src_mean, dst_mean, _, _, cov = weighted_centroids(src_f, dst_f, w_norm)

        try:
            horn = solve_rotation_horn(
                cov,
                eig_min_gap=self.horn_eig_min_gap,
                eig_jitter=self.horn_eig_jitter,
            )
            R_c, sol_ok = horn["R"], horn["ok"]
        except RuntimeError:
            return R, t, ok, sc, dc

        # the translation that moves the src center onto the dst center
        t_c = dst_mean - (src_mean.unsqueeze(1) @ R_c.transpose(-2, -1)).squeeze(1)
        sol_ok = sol_ok & torch.isfinite(t_c).all(dim=-1)

        # write the valid fits back to their anchors
        if sol_ok.any():
            valid_idx = cand_idx[sol_ok]
            R[valid_idx] = R_c[sol_ok].to(orig_dtype)
            t[valid_idx] = t_c[sol_ok].to(orig_dtype)
            ok[valid_idx] = True
            sc[valid_idx] = src_mean[sol_ok]
            dc[valid_idx] = dst_mean[sol_ok]

        return R, t, ok, sc, dc

    def _se3_fit_loss(
        self,
        R: torch.Tensor,
        tr: torch.Tensor,
        ok: torch.Tensor,
        anchor_idx: torch.Tensor,
        object_idx_map_q: torch.Tensor,   # [H, W] long, -1 == unassigned
        se3_local_t: torch.Tensor,        # [M, 4, 4]
        se3_valid_t: torch.Tensor,        # [M]
        src_mean: torch.Tensor,           # [N_anchor, 3] weighted center at the query frame
        dst_mean: torch.Tensor,           # [N_anchor, 3] weighted center at frame t
    ) -> Dict[str, object]:
        """
        Compare one frame's fits with the GT motion of each anchor's object (loss in the class docstring).

        Returns a dict:
            loss_sum: Loss summed over the anchors that have both a valid fit and a GT motion.
            n_fits: Number of those anchors.
            One entry per METRIC_KEYS: the metric summed over the same anchors, for logging.
        """
        gt_R, gt_t, gt_ok = _gt_se3_per_anchor(object_idx_map_q.reshape(-1)[anchor_idx], se3_local_t, se3_valid_t)
        both = ok & gt_ok
        if not both.any():
            return {"loss_sum": safe_zero_from_tensor(R), "n_fits": 0, **dict.fromkeys(self.METRIC_KEYS, 0.0)}

        R_gt = gt_R[both].float()
        t_gt = gt_t[both].float()
        rot_err = self._rotation_error_rad(R[both].float(), R_gt)                         # [K]
        land_err = self._landing_error(src_mean[both].float(), dst_mean[both].float(), R_gt, t_gt)  # [K]
        land_huber = F.huber_loss(land_err, torch.zeros_like(land_err), delta=self.land_huber_delta,
                                  reduction='none')                                        # [K]
        loss = rot_err + land_huber * self.alpha                                           # [K]

        with torch.no_grad():
            trans_err = (tr[both].float() - t_gt).square().sum(-1).add(1e-12).sqrt()       # [K]
            metrics = {
                "rot_err_deg": float(torch.rad2deg(rot_err).sum()),
                "trans_err": float(trans_err.sum()),
                "land_err": float(land_err.sum()),
                "land_huber": float(land_huber.sum()),
            }
        return {"loss_sum": loss.sum(), "n_fits": int(both.sum()), **metrics}

    @staticmethod
    def _rotation_error_rad(R_pred: torch.Tensor, R_gt: torch.Tensor) -> torch.Tensor:
        """
        Angle in radians between two rotations, computed as atan2(sin, cos).

        The clamp on sin keeps the gradient finite when the rotations are equal.
        """
        R_rel = R_pred @ R_gt.transpose(-2, -1)                           # [K, 3, 3]
        cos_th = (R_rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5   # [K]
        skew = (R_rel - R_rel.transpose(-2, -1)) * 0.5                    # [K, 3, 3]
        sin_th = (skew * skew).sum((-2, -1)).clamp_min(1e-20).sqrt() / (2.0 ** 0.5)
        return torch.atan2(sin_th, cos_th)

    @staticmethod
    def _landing_error(src_mean: torch.Tensor, dst_mean: torch.Tensor, R_gt: torch.Tensor,
                       t_gt: torch.Tensor) -> torch.Tensor:
        """Landing error: distance between dst_mean, where the fit moves src_mean, and where the GT moves it."""
        # do not detach src_mean: the predictions would circle the target instead of converging
        gt_land = (src_mean.unsqueeze(1) @ R_gt.transpose(-2, -1)).squeeze(1) + t_gt
        return (dst_mean - gt_land).square().sum(-1).add(1e-12).sqrt()
