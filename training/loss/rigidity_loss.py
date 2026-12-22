"""Rigidity-embedding losses: SE(3) affinity (from GT object motions) and tracking affinity (from GT tracks)."""
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_zero_from_tensor(x: torch.Tensor) -> torch.Tensor:
    """Return a graph-attached zero on the same device/dtype as *x*."""
    return x.flatten()[:1].nan_to_num(0.0).sum() * 0.0


def pairwise_motion_differences(
    object_se3: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Per frame, the rotation angle and translation distance between every two objects' motions.

    Args:
        object_se3: Query-relative poses with shape ``[T, M, 4, 4]``.
        valid: Optional per-frame/object validity mask ``[T, M]``.

    Returns:
        ``(rotation_angles, translation_distances, frame_valid)`` with pairwise
        tensors shaped ``[T, M, M]`` and validity shaped ``[T, M]``.
    """
    poses = object_se3.float()
    if poses.ndim != 4 or poses.shape[-2:] != (4, 4):
        raise ValueError(f"object_se3 must be [T,M,4,4], got {tuple(poses.shape)}")

    rotations = poses[..., :3, :3]
    translations = poses[..., :3, 3]

    # trace(Ri^T Rj) == sum(Ri * Rj): contract straight to [T, M, M]
    traces = torch.einsum('tmij,tnij->tmn', rotations, rotations)
    cos_angles = ((traces - 1.0) * 0.5).clamp(-1.0, 1.0)
    rotation_angles = torch.acos(cos_angles)

    translation_deltas = translations[:, :, None, :] - translations[:, None, :, :]
    translation_distances = translation_deltas.norm(dim=-1)

    frame_valid = torch.isfinite(poses).all(dim=(-1, -2))
    if valid is not None:
        valid = valid.bool()
        if valid.shape != frame_valid.shape:
            raise ValueError(
                f"object_se3_valid must be {tuple(frame_valid.shape)}, got {tuple(valid.shape)}"
            )
        frame_valid = frame_valid & valid

    return rotation_angles, translation_distances, frame_valid


class RigidityContrastiveLoss(nn.Module):
    """
    SE(3) affinity loss: pixels on objects that move alike should have similar embeddings.

    - Samples: up to max_samples pixels with object labels, from all frames.
    - Target: A(i, j) = exp(-max_t [(angle / sigma_r)^2 + (dist / sigma_t)^2] / tau), where angle and dist are
      the rotation and translation differences between the GT motions of objects i and j. 1 = same motion.
    - Loss: KL(A with rows summing to 1 || softmax(cosine similarity / temp)).

    track_affinity_loss is the same loss with the target from GT tracks, so it needs no object labels.
    """

    def __init__(
        self,
        temp: float = 0.07,
        max_samples: int = 4096,
        se3_affinity_sigma_r: float = 0.12,
        se3_affinity_sigma_t: float = 0.06,
        se3_affinity_tau: float = 5.0,
    ):
        super().__init__()
        self.temp = float(temp)
        self.max_samples = int(max_samples)
        self.se3_affinity_sigma_r = float(se3_affinity_sigma_r)
        self.se3_affinity_sigma_t = float(se3_affinity_sigma_t)
        self.se3_affinity_tau = float(se3_affinity_tau)
        for name, value in (
            ("se3_affinity_sigma_r", self.se3_affinity_sigma_r),
            ("se3_affinity_sigma_t", self.se3_affinity_sigma_t),
            ("se3_affinity_tau", self.se3_affinity_tau),
        ):
            if value <= 0.0:
                raise ValueError(f"{name} must be > 0, got {value}")

    def forward(
        self,
        rigid_emb: torch.Tensor,
        object_idx_map: Optional[torch.Tensor],
        object_se3: Optional[torch.Tensor],
        object_se3_valid: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Mean over clips of the KL loss in the class docstring. 0 without object labels."""
        if object_idx_map is None or object_se3 is None:
            return safe_zero_from_tensor(rigid_emb)

        B, _, _, _, D = rigid_emb.shape
        emb_flat = rigid_emb.reshape(B, -1, D)    # [B, N*H*W, D]: the pixels of all frames
        labels_flat = object_idx_map.to(device=emb_flat.device).reshape(B, -1).long()
        object_se3 = object_se3.to(device=emb_flat.device)
        if object_se3_valid is not None:
            object_se3_valid = object_se3_valid.to(device=emb_flat.device)

        # per clip: sample pixels with GT motion, then KL to their target affinity
        losses = []
        for b in range(B):
            valid_b = object_se3_valid[b] if object_se3_valid is not None else None
            sampled = self._sample_pixels_with_object_motion(
                emb_flat[b], labels_flat[b], valid_b, num_objects=int(object_se3.shape[2])
            )
            if sampled is None:
                continue
            emb_s, labels_s = sampled

            # affinity between the sampled pixels' objects, then spread to every pixel pair
            used, remapped = torch.unique(labels_s, sorted=True, return_inverse=True)
            affinity = self._object_motion_affinity(
                object_se3[b][:, used],
                valid=valid_b[:, used] if valid_b is not None else None,
                sigma_r=self.se3_affinity_sigma_r,
                sigma_t=self.se3_affinity_sigma_t,
                affinity_tau=self.se3_affinity_tau,
            ).to(dtype=emb_s.dtype)
            loss = self._kl_to_target_affinity(emb_s, affinity[remapped[:, None], remapped[None, :]])
            if loss is not None:
                losses.append(loss)

        if not losses:
            return safe_zero_from_tensor(rigid_emb)
        return torch.stack(losses).mean()

    def _sample_pixels_with_object_motion(self, emb, labels, se3_valid, num_objects):
        """
        Up to max_samples pixels whose object has GT motion in every frame, as (embeddings, labels).
        None if fewer than 2 such pixels.
        """
        keep = (labels >= 0) & (labels < num_objects)
        if se3_valid is not None:
            # objects missing motion in some frame are dropped before sampling, so they cannot use up the budget
            complete = se3_valid.bool().all(dim=0)
            keep = keep & complete[labels.clamp(0, max(num_objects - 1, 0))]
        if keep.sum() < 2:
            return None
        emb, labels = emb[keep], labels[keep]
        if self.max_samples > 0 and emb.shape[0] > self.max_samples:
            perm = torch.randperm(emb.shape[0], device=emb.device)[:self.max_samples]
            emb, labels = emb[perm], labels[perm]
        return emb, labels

    @staticmethod
    def _object_motion_affinity(
        object_se3: torch.Tensor,
        valid: Optional[torch.Tensor],
        sigma_r: float,
        sigma_t: float,
        affinity_tau: float,
    ) -> torch.Tensor:
        """[M, M] affinity between objects (formula in the class docstring), NaN for pairs not valid in every frame."""
        rotation_angles, translation_distances, frame_valid = pairwise_motion_differences(
            object_se3, valid=valid,
        )
        pair_valid = frame_valid[:, :, None] & frame_valid[:, None, :]
        pair_complete = pair_valid.all(dim=0)

        # per frame, the squared motion difference of each object pair
        distance_squared_t = (
            (rotation_angles / float(sigma_r)).square()
            + (translation_distances / float(sigma_t)).square()
        )
        # its worst frame among those where both objects are valid; NaN unless both are valid in every frame
        neg_inf = torch.full_like(distance_squared_t, -torch.inf)
        safe_distance_squared_t = torch.where(pair_valid, distance_squared_t, neg_inf)
        distance_squared = safe_distance_squared_t.amax(dim=0)
        nan = torch.full_like(distance_squared, torch.nan)
        distance_squared = torch.where(pair_complete, distance_squared, nan)

        # an object always matches itself
        diag = torch.arange(object_se3.shape[1], device=object_se3.device)
        valid_diag = frame_valid.all(dim=0)
        valid_diag_idx = diag[valid_diag]
        if valid_diag_idx.numel() > 0:
            distance_squared[valid_diag_idx, valid_diag_idx] = 0.0

        return torch.exp(-distance_squared / float(affinity_tau))

    def _kl_to_target_affinity(
        self, emb: torch.Tensor, target: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """
        KL divergence between each row of target (scaled to sum to 1) and the softmax of the embeddings'
        cosine similarities divided by temp, averaged over rows.

        target is a [P, P] affinity between P pixels. NaN entries and the diagonal are left out. None if
        there are fewer than 2 pixels or no row has a positive target.
        """
        if emb.shape[0] < 2:
            return None
        emb = F.normalize(emb, dim=-1, eps=1e-6)
        logits = (emb @ emb.T) / max(self.temp, 1e-6)

        # leave out NaN targets and self-pairs
        eye = torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
        entry_valid = torch.isfinite(target) & ~eye
        target = torch.where(entry_valid, target.clamp_min(0.0), torch.zeros_like(target))

        row_sum = target.sum(dim=1, keepdim=True)
        valid_rows = row_sum.squeeze(1) > 1e-12
        if not valid_rows.any():
            return None

        logits = logits.masked_fill(~entry_valid, -torch.inf)
        target_prob = target / row_sum.clamp_min(1e-12)

        # KL(target || softmax) per row, with 0 log 0 = 0
        log_probs = F.log_softmax(logits[valid_rows], dim=1)
        target_prob = target_prob[valid_rows]
        positive = target_prob > 0
        log_probs = torch.where(positive, log_probs, torch.zeros_like(log_probs))
        target_log = torch.where(
            positive,
            target_prob.clamp_min(1e-12).log(),
            torch.zeros_like(target_prob),
        )
        return (target_prob * (target_log - log_probs)).sum(dim=1).mean()

    def _track_rigidity_affinity(
        self,
        pos: torch.Tensor,   # [N, P, 3] GT positions of P tracks over N frames
        vld: torch.Tensor,   # [N, P] per-frame track validity
        q: int,
        sigma: float,
    ) -> torch.Tensor:
        """[P, P] affinity between tracks (formula in track_affinity_loss), NaN for pairs with fewer than 2 frames."""
        vld = vld & torch.isfinite(pos).all(-1)
        pos = torch.nan_to_num(pos, nan=0.0, posinf=0.0, neginf=0.0)

        # one frame at a time: a full [N, P, P] tensor would take too much memory
        d_q = torch.cdist(pos[q], pos[q])                    # [P, P]
        d_max = d_q.clone()
        d_min = d_q.clone()
        n_valid = torch.zeros_like(d_q, dtype=torch.int32)
        for t in range(pos.shape[0]):
            d_t = torch.cdist(pos[t], pos[t])                # [P, P]
            pv = vld[t][:, None] & vld[t][None, :] & torch.isfinite(d_t)
            d_max = torch.where(pv, torch.maximum(d_max, d_t), d_max)
            d_min = torch.where(pv, torch.minimum(d_min, d_t), d_min)
            n_valid += pv.int()

        dev = d_max - d_min                                  # distance spread over the clip
        A = torch.exp(-(dev ** 2) / (sigma ** 2))
        return torch.where(n_valid >= 2, A, torch.full_like(A, float("nan")))

    def _project_to_pixel(self, pts_cam: torch.Tensor, K: torch.Tensor, H: int, W: int):
        """Pinhole-project to linear pixel ids; rounding matches the dataset convention."""
        z = pts_cam[:, 2]
        safe_z = torch.where(z.abs() > 1e-8, z, torch.full_like(z, 1e-8))
        u = K[:, 0, 0] * pts_cam[:, 0] / safe_z + K[:, 0, 2]
        v = K[:, 1, 1] * pts_cam[:, 1] / safe_z + K[:, 1, 2]
        uu = torch.floor(u + 0.5).long()
        vv = torch.floor(v + 0.5).long()
        ok = (
            (z > 1e-8)
            & torch.isfinite(u) & torch.isfinite(v)
            & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        )
        return vv.clamp(0, H - 1) * W + uu.clamp(0, W - 1), ok

    def track_affinity_loss(
        self,
        rigid_emb: torch.Tensor,     # [B, N, H, W, D] per-frame rigid embedding
        traj: torch.Tensor,          # [B, N, H, W, 3] GT track positions, common frame
        valid: torch.Tensor,         # [B, N, H, W] per-frame track validity
        visibility: torch.Tensor,    # [B, N, H, W] per-frame track visibility
        track_local: torch.Tensor,   # [B, N, H, W, 3] GT tracks in per-frame camera coords
        intrinsics: torch.Tensor,    # [B, N, 3, 3]
        query_frame_idx: int,
        sigma: float,
        max_samples: int,
    ) -> torch.Tensor:
        """
        Tracking affinity loss: tracks that keep the same 3D distance to each other should have similar
        embeddings. Needs GT tracks but no object labels.

        - Samples: up to max_samples visible track points from all frames, each with the embedding at its pixel.
        - Target: A(i, j) = exp(-spread^2 / sigma^2), where spread is the largest minus the smallest distance
          between tracks i and j over the clip. Pairs with GT in fewer than 2 common frames are ignored.
        - Loss: the same KL as in forward.
        """
        B, N, H, W, D = rigid_emb.shape
        q = int(query_frame_idx)
        emb_flat = rigid_emb.reshape(B, N, H * W, D)
        traj_flat = traj.reshape(B, N, H * W, 3).float()
        valid_flat = valid.reshape(B, N, H * W).bool()
        vis_flat = visibility.reshape(B, N, H * W).bool()
        local_flat = track_local.reshape(B, N, H * W, 3).float()

        losses = []
        for b in range(B):
            sampled = self._sample_visible_track_pixels(
                valid_flat[b, q], vis_flat[b], local_flat[b], intrinsics[b], max_samples, H, W
            )
            if sampled is None:
                continue
            f_idx, t_idx, pix, in_image = sampled

            # target between the sampled tracks, then spread to every sampled (frame, track) pair in the image
            tid, row = torch.unique(t_idx, return_inverse=True)             # [P] tracks, [S] row in A
            A = self._track_rigidity_affinity(traj_flat[b][:, tid], valid_flat[b][:, tid], q, sigma)
            row_in = row[in_image]
            loss = self._kl_to_target_affinity(
                emb_flat[b][f_idx[in_image], pix[in_image]], A[row_in[:, None], row_in[None, :]]
            )
            if loss is not None:
                losses.append(loss)

        if not losses:
            return safe_zero_from_tensor(rigid_emb)
        return torch.stack(losses).mean()

    def _sample_visible_track_pixels(self, anchor, visible, track_local, K, max_samples, H, W):
        """
        Up to max_samples (frame, track) pairs where the track is visible, and the pixel each lands on in
        its frame. Returns (frame, track, pixel, in_image), or None if fewer than 2 land in the image.
        """
        # a track is identified by its query-frame pixel (anchor = the query pixels with GT)
        pairs = (visible & anchor[None]).nonzero(as_tuple=False)      # [S, 2] (frame, track)
        if pairs.shape[0] < 2:
            return None
        if max_samples > 0 and pairs.shape[0] > max_samples:
            perm = torch.randperm(pairs.shape[0], device=pairs.device)[:max_samples]
            pairs = pairs[perm]
        f_idx, t_idx = pairs[:, 0], pairs[:, 1]
        pix, in_image = self._project_to_pixel(track_local[f_idx, t_idx], K[f_idx].float(), H, W)
        if int(in_image.sum()) < 2:
            return None
        return f_idx, t_idx, pix, in_image
