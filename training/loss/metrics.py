"""Lightweight validation metrics for predicted rigidity embeddings."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.loss.rigidity_loss import pairwise_motion_differences


def pairwise_motion_distances(
    object_se3: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce raw per-frame SE(3) differences to per-object-pair maxima.

    Incomplete objects/pairs are marked with ``+inf`` so callers cannot
    accidentally interpret missing motion evidence as identical motion.
    """
    rot_t, trans_t, frame_valid = pairwise_motion_differences(object_se3, valid=valid)
    pair_complete = (frame_valid[:, :, None] & frame_valid[:, None, :]).all(dim=0)
    object_complete = frame_valid.all(dim=0)

    inf_rot = torch.full_like(rot_t, torch.inf)
    inf_trans = torch.full_like(trans_t, torch.inf)
    d_rot = torch.where(pair_complete[None], rot_t, inf_rot).amax(dim=0)
    d_trans = torch.where(pair_complete[None], trans_t, inf_trans).amax(dim=0)

    diag = object_complete.nonzero(as_tuple=False).squeeze(-1)
    if diag.numel() > 0:
        d_rot[diag, diag] = 0.0
        d_trans[diag, diag] = 0.0
    return d_rot, d_trans, pair_complete, object_complete


def roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> Optional[torch.Tensor]:
    """Binary ROC-AUC via Mann-Whitney ranks, including average tie ranks."""
    scores = scores.float().reshape(-1)
    labels = labels.bool().reshape(-1)
    finite = torch.isfinite(scores)
    scores = scores[finite]
    labels = labels[finite]
    n_pos = labels.sum()
    n_neg = (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return None

    order = torch.argsort(scores)
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    _, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    ends = counts.cumsum(dim=0)
    starts = ends - counts
    average_ranks = (starts.to(scores.dtype) + 1.0 + ends.to(scores.dtype)) * 0.5
    ranks = torch.repeat_interleave(average_ranks, counts)
    rank_sum_pos = ranks[sorted_labels].sum()
    u_pos = rank_sum_pos - n_pos.to(scores.dtype) * (n_pos.to(scores.dtype) + 1.0) * 0.5
    auc = u_pos / (n_pos.to(scores.dtype) * n_neg.to(scores.dtype))
    return auc.clamp(0.0, 1.0)


class RigidityEmbeddingAUC(nn.Module):
    """ROC-AUC of cosine similarity for same-vs-different GT rigid motion.

    A fixed number of pixels is sampled across all frames. Pair labels come
    from physical GT motion tolerances, not the shaped affinity used for
    training. The returned keys are omitted when GT is missing or contains
    only one pair class, avoiding NaNs in validation running means.
    """

    def __init__(
        self,
        rot_tol: float = 0.1,
        trans_tol: float = 0.05,
        pair_points: int = 1024,
        seed: int = 0,
    ):
        super().__init__()
        self.rot_tol = float(rot_tol)
        self.trans_tol = float(trans_tol)
        self.pair_points = int(pair_points)
        self.seed = int(seed)
        if self.rot_tol < 0.0 or self.trans_tol < 0.0:
            raise ValueError("motion tolerances must be non-negative")
        if self.pair_points < 2:
            raise ValueError("pair_points must be at least 2")

    @torch.no_grad()
    def forward(self, rigid_emb: torch.Tensor, gt: Dict) -> Dict[str, torch.Tensor]:
        object_idx_map = gt.get("object_idx_map")
        object_se3 = gt.get("object_se3_world")
        object_se3_valid = gt.get("object_se3_valid")
        if object_idx_map is None or object_se3 is None:
            return {}

        aucs = []
        positive_rates = []
        B, _, _, _, D = rigid_emb.shape
        for b in range(B):
            valid_b = object_se3_valid[b] if object_se3_valid is not None else None
            d_rot, d_trans, _, object_complete = pairwise_motion_distances(
                object_se3[b], valid=valid_b,
            )
            M = int(object_complete.numel())

            emb_flat = rigid_emb[b].reshape(-1, D)
            labels_flat = object_idx_map[b].reshape(-1).long()
            # sample a small pool of pixels first: checking every embedding for NaN would need a lot of memory
            generator = torch.Generator(device=rigid_emb.device)
            generator.manual_seed(self.seed + b)
            total_pixels = int(labels_flat.numel())
            draw_count = min(total_pixels, max(self.pair_points * 8, self.pair_points))
            if draw_count == total_pixels:
                candidate_idx = torch.arange(total_pixels, device=rigid_emb.device)
            else:
                candidate_idx = torch.randint(
                    0, total_pixels, (draw_count,), generator=generator,
                    device=rigid_emb.device,
                ).unique()
                order = torch.randperm(
                    candidate_idx.numel(), generator=generator, device=rigid_emb.device,
                )
                candidate_idx = candidate_idx[order]

            candidate_labels = labels_flat[candidate_idx]
            label_valid = (candidate_labels >= 0) & (candidate_labels < M)
            candidate_idx = candidate_idx[label_valid]
            candidate_labels = candidate_labels[label_valid]
            complete = object_complete[candidate_labels]
            candidate_idx = candidate_idx[complete]
            finite = torch.isfinite(emb_flat[candidate_idx]).all(dim=-1)
            candidate_idx = candidate_idx[finite][: self.pair_points]
            if candidate_idx.numel() < 2:
                continue

            emb = F.normalize(emb_flat[candidate_idx].float(), dim=-1, eps=1e-6)
            object_labels = labels_flat[candidate_idx]
            similarity = emb @ emb.T
            positive = (
                (d_rot[object_labels[:, None], object_labels[None, :]] <= self.rot_tol)
                & (d_trans[object_labels[:, None], object_labels[None, :]] <= self.trans_tol)
            )
            row, col = torch.triu_indices(
                similarity.shape[0], similarity.shape[1], offset=1, device=similarity.device,
            )
            pair_scores = similarity[row, col]
            pair_positive = positive[row, col]
            auc = roc_auc(pair_scores, pair_positive)
            if auc is None:
                continue
            aucs.append(auc)
            positive_rates.append(pair_positive.float().mean())

        if not aucs:
            return {
                "emb_pair_auc_valid_fraction": rigid_emb.new_tensor(0.0).float(),
            }
        return {
            "emb_pair_auc_motion": torch.stack(aucs).mean(),
            "emb_pair_pos_rate": torch.stack(positive_rates).mean(),
            "emb_pair_auc_valid_fraction": rigid_emb.new_tensor(
                len(aucs) / max(B, 1)
            ).float(),
        }
