import datetime
import gc
import itertools
import json
import math
import os
import random
import shutil
import time

import hydra
import torch
import torch.distributed as dist
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import (
    DataLoaderConfiguration,
    DynamoBackend,
    InitProcessGroupKwargs,
    ProjectConfiguration,
    TorchDynamoPlugin,
    set_seed,
)
from hydra.core.hydra_config import HydraConfig
from omegaconf import open_dict

from training.dataset import create_dataloader
from training.utils.distributed import get_rank, setup_for_distributed
from training.utils.general import move_to_device
from training.utils.logging import MetricLogger, SmoothedValue, get_logger, is_logging_process, print_config
from training.utils.scheduler import build_scheduler


class Trainer:
    """Accelerate (DDP / FSDP / DeepSpeed) training loop for MoSE3."""

    # validation metrics that some samples do not have
    OPTIONAL_VALIDATION_METRIC_KEYS = (
        "emb_pair_auc_motion",
        "emb_pair_pos_rate",
        "emb_pair_auc_valid_fraction",
    )

    # the loss outputs that are logged; the others are dropped
    LOGGED_LOSS_KEYS = {
        "loss_track_3d",     # 3D L1 after scale alignment; not trained on by default (track_loss_weight 0)
        "loss_vis",
        "loss_rigid",
        "loss_track_affinity",
        "loss_se3_explicit",
        "loss_total",
        "loss_track_grad",   # change of the 3D error between adjacent query-frame pixels (not a gradient norm)
        "loss_track_temporal",
        "loss_track_z",
        "loss_track_2d",
        "track_2d_median",   # median per-axis 2D error, in half-diagonal units
        "track_2d_px",       # loss_track_2d in pixels (mean per-axis error)
        "se3_trans_err",     # translation error of the fit; grows with rotation error x depth
        "se3_land_err",      # distance from the fit's center to where the GT motion puts it
        "se3_land_huber",    # Huber of se3_land_err: the translation term of loss_se3_explicit, before se3_alpha
        "se3_rot_err_deg",
        "pred_to_gt_scale_mean",  # mean over the batch of the scale fitted from the prediction to the GT
        "grad_norm_pre_clip",
    }

    def __init__(self, cfg):
        self.cfg = cfg

        with open_dict(cfg):
            cfg.job_logging_cfg = HydraConfig.get().job_logging

        # random seed (applied per process in build_accelerator)
        if cfg.random_seed is None:
            cfg.random_seed = random.randint(1, 10000)

        ## 1. Build accelerator
        self.build_accelerator()

        print_config(cfg)

        ## 2. Prepare model
        self.log_info("Preparing model...")
        self.model = hydra.utils.instantiate(self.cfg.model)
        self.n_learnable_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.n_parameters = sum(p.numel() for p in self.model.parameters())
        self.accelerator.wait_for_everyone()

        ## 3. Prepare dataloader
        self.log_info("Making train dataloader...")
        self.train_loader = create_dataloader(cfg, 'train')
        self.log_info("Making test dataloader...")
        self.test_loader = create_dataloader(cfg, 'test')
        self.accelerator.wait_for_everyone()
        self.log_info(f"Train loader length (one rank): {len(self.train_loader)}")
        self.log_info(f"Test loader length: {len(self.test_loader)}")

        ## 4. Prepare optimizer and scheduler (with FSDP, the model is prepared first)
        if self.cfg.get("fsdp_plugin"):
            self.model = self.accelerator.prepare(self.model)
            self.accelerator.wait_for_everyone()

            self.optimizer = self.build_optimizer(self.cfg.train.optimizer, self.model)
            self.log_info(f"optimizer: {self.optimizer}")
        else:
            self.optimizer = self.build_optimizer(self.cfg.train.optimizer, self.model)
            self.log_info(f"optimizer: {self.optimizer}")

            self.model = self.accelerator.prepare(self.model)
            self.accelerator.wait_for_everyone()

        # Create the LR scheduler
        self.iters_per_epoch = self.cfg.train.iters_per_epoch if self.cfg.train.iters_per_epoch > 0 else len(self.train_loader)
        self.opt_steps_per_epoch = self.iters_per_epoch // self.cfg.train.gradient_accumulation_steps  # logging step axis
        self.cfg.train.lr_scheduler.total_steps = self.cfg.train.num_epoch * self.iters_per_epoch
        self.log_info(f"Total step for lr scheduler: {self.cfg.train.lr_scheduler.total_steps} ({self.cfg.train.num_epoch} * {self.iters_per_epoch})")

        # the decay starts at a fixed epoch, so resuming a run does not restart it
        decay_start_epoch = self.cfg.train.lr_scheduler.get("decay_start_epoch", None)
        if decay_start_epoch is not None:
            with open_dict(self.cfg.train.lr_scheduler):
                self.cfg.train.lr_scheduler.pop("decay_start_epoch")
                self.cfg.train.lr_scheduler.decay_start = (
                    -1 if decay_start_epoch < 0 else int(decay_start_epoch) * self.iters_per_epoch
                )
            self.log_info(f"LR decay starts at epoch {decay_start_epoch} (step {self.cfg.train.lr_scheduler.decay_start})")
        self.lr_scheduler = build_scheduler(
            self.cfg.train.lr_scheduler, optimizer=self.optimizer
        )
        self.log_info(f"LRScheduler: {self.lr_scheduler}")

        ## 5. Prepare accelerate training
        self.prepare_training()

        self.train_loss = hydra.utils.instantiate(cfg.loss.train_loss)
        self.test_loss = hydra.utils.instantiate(cfg.loss.train_loss, **cfg.loss.test_overrides)

    def build_optimizer(self, cfg_optimizer, model):
        """AdamW; no weight decay on biases and 1-D params. Four groups (tracking blocks / rest x decay / no
        decay), all at one learning rate."""
        tracking_block_params = []
        other_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            if name.startswith("tracking_blocks."):
                tracking_block_params.append((name, param))
            else:
                other_params.append((name, param))

        def split_decay(params):
            decay = []
            no_decay = []
            for name, param in params:
                if param.ndim <= 1 or name.endswith(".bias"):
                    no_decay.append(param)
                else:
                    decay.append(param)
            return decay, no_decay

        tracking_decay, tracking_no_decay = split_decay(tracking_block_params)
        other_decay, other_no_decay = split_decay(other_params)

        groups = [
            {"params": tracking_no_decay, "weight_decay": 0.0, "lr": cfg_optimizer.lr},
            {"params": tracking_decay, "weight_decay": cfg_optimizer.weight_decay, "lr": cfg_optimizer.lr},
            {"params": other_no_decay, "weight_decay": 0.0, "lr": cfg_optimizer.lr},
            {"params": other_decay, "weight_decay": cfg_optimizer.weight_decay, "lr": cfg_optimizer.lr},
        ]
        return torch.optim.AdamW(groups, lr=cfg_optimizer.lr, betas=tuple(cfg_optimizer.betas), weight_decay=0.0)

    def prepare_training(self):
        # Wrap the optimizer and scheduler with accelerate (don't wrap the dataloader)
        (
            self.optimizer,
            self.lr_scheduler,
        ) = self.accelerator.prepare(
            self.optimizer, self.lr_scheduler
        )

        self.accelerator.wait_for_everyone()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        if self.accelerator.is_main_process:
            self.accelerator.init_trackers(self.cfg.log.get("wandb_project") or os.path.basename(self.cfg.log.output_dir))

        # Report the training info
        self.log_info("***** Running training *****")
        self.log_info(f"LR = {self.cfg.train.optimizer.lr:.8f}")
        self.log_info(f"Weight Decay = {self.cfg.train.optimizer.weight_decay:.8f}")
        self.log_info(
            f"Gradient Accumulation steps = {self.accelerator.gradient_accumulation_steps}"
        )
        self.log_info(f"Number of epochs = {self.cfg.train.num_epoch}")
        self.log_info(
            f"Number of training steps per epoch = {self.iters_per_epoch}"
        )
        self.log_info(
            f"Number of total training steps = {self.iters_per_epoch * self.cfg.train.num_epoch}"
        )
        self.log_info(
            f"Number of model parameters = {self.n_parameters / 1e6:.2f}M"
        )
        self.log_info(
            f"Number of model trainable parameters = {self.n_learnable_parameters / 1e6:.2f}M"
        )

        # Auto resume the checkpoint
        latest_epoch = self.auto_resume()
        self.initial_global_step = self.opt_steps_per_epoch * latest_epoch
        self.first_epoch = latest_epoch

        # must come after auto_resume, which restores base_lrs from the checkpoint
        sched = getattr(self.lr_scheduler, "scheduler", self.lr_scheduler)
        if hasattr(sched, "base_lrs") and hasattr(sched, "lr_lambdas"):
            base_lr = max(sched.base_lrs)
            lr_now = base_lr * sched.lr_lambdas[0](sched.last_epoch)
            self.log_info(f"LR plan: base {base_lr:.2e} | ep{self.first_epoch} starts at {lr_now:.2e}")

        os.makedirs(self.cfg.log.ckpt_dir, exist_ok=True)

    def before_epoch(self, epoch):
        # reseed the per-epoch draw: training clips and batch shapes change every epoch, validation stays fixed
        seed = self.cfg.train.base_seed
        self.train_loader.dataset.set_epoch(epoch, base_seed=seed)
        self.train_loader.batch_sampler.set_epoch(epoch, base_seed=seed)
        self.test_loader.dataset.set_epoch(0, base_seed=seed)

    def get_batch_size(self, batch):
        if isinstance(batch, (list, tuple)) and len(batch) > 0:
            return self.get_batch_size(batch[0])
        if isinstance(batch, dict):
            for value in batch.values():
                batch_size = self.get_batch_size(value)
                if batch_size is not None:
                    return batch_size
            return None
        if torch.is_tensor(batch) and batch.ndim > 0:
            return int(batch.shape[0])
        return None

    def get_logged_output(self, output, mode: str = "train"):
        logged = {
            key: value
            for key, value in output.items()
            if key in self.LOGGED_LOSS_KEYS
        }
        if mode != "train":
            for key, value in output.items():
                if key == "epe" or key.startswith("acc_") or key.startswith("emb_"):
                    logged[key] = value
        return logged

    def _count_ahead(self, loader, accum_steps):
        """Gradient accumulation: read each optimizer step's batches first, so the rigid and explicit-SE3
        losses average over that step's labelled clips on all ranks, as they do without accumulation."""
        assert self.iters_per_epoch % accum_steps == 0, "iters_per_epoch must be a multiple of gradient_accumulation_steps"
        batches = itertools.islice(loader, self.iters_per_epoch)
        while window := list(itertools.islice(batches, accum_steps)):
            n = torch.tensor(float(sum(self.train_loss.has_rigid_gt(b) for b in window)), device=self.accelerator.device)
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(n)
            n = n.item()
            self.train_loss.step_active_scale = accum_steps * self.accelerator.num_processes / n if n > 0 else 0.0
            yield from window

    def _backward_or_skip_on_nan_loss(self, loss, epoch, it):
        """
        Run backward, or skip it and zero the gradients on every rank if any rank's loss is non-finite.

        The flag is all-reduced (MAX), so all ranks take the same branch and DDP's backward never desyncs.

        Returns:
            True if backward was skipped.
        """
        nan_flag = torch.tensor(
            0.0 if math.isfinite(loss.item()) else 1.0,
            device=self.accelerator.device,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(nan_flag, op=dist.ReduceOp.MAX)
        loss_is_nan = nan_flag.item() > 0
        if loss_is_nan:
            self.log_info(
                f"[NaN SKIP] non-finite loss on some rank at epoch={epoch} it={it} "
                f"global_step={self.global_step} — skipping backward and zeroing gradients."
            )
            self.optimizer.zero_grad(set_to_none=True)
        else:
            self.accelerator.backward(loss)
        return loss_is_nan

    def _has_nan_grads(self, epoch, it):
        """
        Check every rank for non-finite gradients, and zero them on every rank if any has one.

        The flag is all-reduced (MAX), so all ranks skip the optimizer step together. Ranks with bad
        gradients print which parameters were hit.

        Returns:
            True if the optimizer step must be skipped.
        """
        named_grads = [
            (name, param.grad.detach())
            for name, param in self.model.named_parameters()
            if param.grad is not None
        ]
        if named_grads:
            grad_norms = torch._foreach_norm(
                [grad for _, grad in named_grads], float("inf")
            )
            nan_grad_flag = (~torch.stack(grad_norms).isfinite().all()).float()
        else:
            nan_grad_flag = torch.zeros(
                (), dtype=torch.float32, device=self.accelerator.device
            )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(nan_grad_flag, op=dist.ReduceOp.MAX)

        if nan_grad_flag.item() <= 0:
            return False

        nan_grad_params = [
            name
            for name, grad in named_grads
            if not torch.isfinite(grad).all()
        ]
        if nan_grad_params:
            print(
                f"[NaN GRAD Rank {get_rank()}] iter {it} epoch {epoch}: "
                f"{len(nan_grad_params)} params with NaN/Inf grads. "
                f"First 5: {nan_grad_params[:5]}",
                force=True,
                flush=True,
            )
        self.optimizer.zero_grad(set_to_none=True)
        return True

    def train(self):
        start_time = time.time()
        self.accelerator.wait_for_everyone()

        max_checkpoints = self.cfg.log.max_checkpoints  # Maximum number of recent checkpoints to keep
        saved_checkpoints = []  # List to track saved checkpoint paths

        for epoch in range(self.first_epoch, self.cfg.train.num_epoch):
            torch.cuda.reset_peak_memory_stats()

            self.before_epoch(epoch)

            # validation before training
            if epoch == self.first_epoch:
                init_val_stats = self.validate(epoch)
                init_log_stats = {
                    **{f"val_{k}": v for k, v in init_val_stats.items()},
                    "epoch": self.first_epoch - 1,
                    "init_val": True,
                }
                if self.accelerator.is_main_process:
                    with open(
                        os.path.join(self.cfg.log.ckpt_dir, "log.txt"),
                        mode="a",
                        encoding="utf-8",
                    ) as f:
                        f.write(json.dumps(init_log_stats) + "\n")
                    self.log_all(init_log_stats, step=self.initial_global_step)

            train_stats = self.train_one_epoch(epoch)

            # Perform validation at the end of each epoch
            val_stats = self.validate(epoch)

            self.accelerator.wait_for_everyone()

            if (
                epoch + 1
            ) % self.cfg.log.ckpt_interval == 0 or epoch + 1 == self.cfg.train.num_epoch:
                if self.accelerator.sync_gradients:
                    self.global_step = self.opt_steps_per_epoch * (epoch + 1)
                    save_path = os.path.join(
                        self.cfg.log.ckpt_dir,
                        f"checkpoint_{epoch}",
                    )
                    self.accelerator.save_state(save_path, safe_serialization=False)
                    self.log_info(
                        f"Saved state for global step {self.global_step}"
                    )

                    # Manage saved checkpoints
                    saved_checkpoints.append(save_path)
                    if self.accelerator.is_main_process and len(saved_checkpoints) > max_checkpoints:
                        oldest_checkpoint = saved_checkpoints.pop(0)
                        if os.path.exists(oldest_checkpoint):
                            shutil.rmtree(oldest_checkpoint)
                            self.log_info(f"Removed old checkpoint: {oldest_checkpoint}")

                self.accelerator.wait_for_everyone()

            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                **{f"val_{k}": v for k, v in val_stats.items()},
                "epoch": epoch,
            }

            if self.accelerator.is_main_process:
                with open(
                    os.path.join(self.cfg.log.ckpt_dir, "log.txt"),
                    mode="a",
                    encoding="utf-8",
                ) as f:
                    f.write(json.dumps(log_stats) + "\n")

                self.log_all(log_stats, step=self.global_step)

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        self.log_info("Training time {}".format(total_time_str))

        self.accelerator.wait_for_everyone()
        self._cleanup_cuda_before_shutdown()
        self.accelerator.wait_for_everyone()

        try:
            self.accelerator.end_training()
        except dist.DistBackendError as exc:
            error_msg = str(exc).lower()
            # training is finished and saved, so NCCL running out of memory at shutdown is harmless
            if "out of memory" in error_msg and "nccl" in error_msg:
                self.log_info(
                    f"Ignoring teardown NCCL OOM in end_training after successful run: {exc}"
                )
            else:
                raise

    def validate(self, epoch):
        self.model.eval()

        self.log_info(f"Start validation for epoch {epoch}")
        with torch.no_grad():
            metric_logger = MetricLogger(delimiter="  ")
            # register these on every rank, so that all ranks reduce the same metrics; empty ones are dropped later
            for metric_name in self.OPTIONAL_VALIDATION_METRIC_KEYS:
                metric_logger.add_meter(metric_name, SmoothedValue())
            header = f"Validation Epoch: [{epoch}]"

            for batch in metric_logger.log_every(
                self.test_loader, self.cfg.train.print_freq, header
            ):
                batch = move_to_device(batch, self.accelerator.device)
                _, details = self.test_loss(self.forward_batch(batch), batch)
                metric_logger.update(**self.get_logged_output(details, mode="valid"))

            metric_logger.synchronize_between_processes()
            self.log_info(f"Validation results: {metric_logger}")

        return {
            k: meter.global_avg
            for k, meter in metric_logger.meters.items()
            if meter.count > 0
        }

    def train_one_epoch(self, epoch):
        self.model.train()
        metric_logger = MetricLogger(delimiter="  ")
        for name, fmt in (("lr", "{value:.6f}"), ("min_lr", "{value:.6f}"),
                          ("batch_size", "{value:.2f}"), ("global_batch_size", "{value:.2f}")):
            metric_logger.add_meter(name, SmoothedValue(window_size=1, fmt=fmt))
        header = "Epoch: [{}]".format(epoch)
        self.global_step = epoch * self.opt_steps_per_epoch

        self.log_info(
            "Start training epoch {}, {} iters per inner epoch. Training dtype {}".format(
                epoch, self.iters_per_epoch, self.cfg.train.model_dtype
            )
        )

        # sums and count of the loss terms in the current accumulation window, for the logged mean
        window_sums, window_n = {}, 0

        accum_steps = self.cfg.train.gradient_accumulation_steps
        loader = self.train_loader if accum_steps == 1 else self._count_ahead(self.train_loader, accum_steps)
        data_fetch_start = time.perf_counter()
        for it, batch in enumerate(metric_logger.log_every(
            loader, self.cfg.train.print_freq, header, total=self.iters_per_epoch
        )):
            self._warn_if_slow_data(time.perf_counter() - data_fetch_start, batch, epoch, it)
            if it >= self.iters_per_epoch:
                break

            with self.accelerator.accumulate(self.model):
                step = self._train_step(batch, epoch, it)
                if step is None:  # non-finite gradients on some rank: every rank skips this step
                    window_sums, window_n = {}, 0
                    continue
                details, counted = step
                if counted:
                    for k, v in details.items():
                        if 'loss' in k:
                            window_sums[k] = window_sums.get(k, 0.0) + v
                    window_n += 1

                if self.accelerator.sync_gradients:
                    grad_norm_pre = float(self.accelerator.clip_grad_norm_(
                        self.model.parameters(), self.cfg.train.clip_grad
                    ))
                    grad_norm = grad_norm_pre * min(1.0, float(self.cfg.train.clip_grad) / (grad_norm_pre + 1e-6))

                if self.accelerator.state.deepspeed_plugin is None:
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                self.lr_scheduler.step()

            data_fetch_start = time.perf_counter()

            if self.accelerator.sync_gradients:
                self.global_step += 1
                window_means = {k: v / window_n for k, v in window_sums.items()} if window_n > 0 else {}
                self._log_train_step(metric_logger, details, window_means, grad_norm_pre, grad_norm,
                                     self.get_batch_size(batch))
                window_sums, window_n = {}, 0

        return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

    def _train_step(self, batch, epoch, it):
        """Forward, loss and backward on one micro-batch.

        Returns ``(details, counted)``: the loss terms averaged over the ranks that kept their loss, and
        whether this micro-step enters the logged window mean. None if some rank's gradients are non-finite.
        """
        batch = move_to_device(batch, device=self.accelerator.device, non_blocking=True)
        with self.accelerator.autocast():
            pred = self.forward_batch(batch)
        loss, details = self.train_loss(pred, batch)
        # a loss above clip_loss contributes no gradient
        clip_excluded = bool(loss > self.cfg.train.clip_loss)
        if clip_excluded:
            loss = loss * 0.0

        loss_is_nan = self._backward_or_skip_on_nan_loss(loss, epoch, it)
        if self._has_nan_grads(epoch, it):
            return None
        return self._gather_loss_terms(details, clip_excluded, loss_is_nan)

    def _gather_loss_terms(self, details, clip_excluded, loss_is_nan):
        """All-gather the loss terms and average them over the ranks whose loss was not clip_loss-excluded.

        Non-loss details stay this rank's values. The step counts toward the logged mean unless every rank
        was excluded; a NaN step counts with all terms 0.
        """
        loss_keys = [k for k in details if 'loss' in k]
        packed = torch.cat(
            [torch.tensor([0.0 if clip_excluded else 1.0], device=self.accelerator.device)]
            + [details[k].detach().float().reshape(1) for k in loss_keys]
        )
        gathered = self.accelerator.gather(packed).reshape(self.accelerator.num_processes, -1)
        kept = gathered[:, 0]
        sums = torch.where(kept[:, None].bool(), gathered[:, 1:], torch.zeros_like(gathered[:, 1:])).sum(dim=0)
        n_kept, *sums = torch.cat([kept.sum().reshape(1), sums]).cpu().tolist()

        out = dict(details)
        for k, s in zip(loss_keys, sums):
            out[k] = 0.0 if loss_is_nan or n_kept == 0 else s / n_kept
        return out, loss_is_nan or n_kept > 0

    def _log_train_step(self, metric_logger, details, window_means, grad_norm_pre, grad_norm, batch_size):
        """Log one optimizer step: window-mean loss terms, the last micro-step's other details, grad norm, LR."""
        output = {k: v for k, v in details.items() if 'loss' not in k}
        output.update(window_means)
        output.update(grad_norm_post=grad_norm, grad_norm_pre_clip=grad_norm_pre)
        logged = self.get_logged_output(output, mode="train")
        if self.global_step % 10 == 0:
            self.log_all(logged, self.global_step, prefix='train')
        metric_logger.update(**logged)
        if batch_size is not None:
            metric_logger.update(batch_size=float(batch_size))
            metric_logger.update(global_batch_size=float(
                batch_size * self.accelerator.num_processes * self.cfg.train.gradient_accumulation_steps
            ))

        lrs = [group["lr"] for group in self.optimizer.param_groups]
        decays = [group["weight_decay"] for group in self.optimizer.param_groups if group["weight_decay"] > 0]
        weight_decay = decays[-1] if decays else None
        metric_logger.update(lr=max(lrs), min_lr=min(lrs), weight_decay=weight_decay, grad_norm=grad_norm)
        self.accelerator.log(
            {"lr": max(lrs), "min_lr": min(lrs), "weight_decay": weight_decay, "grad_norm": grad_norm},
            step=self.global_step,
        )

    def _warn_if_slow_data(self, seconds, batch, epoch, it):
        if seconds <= 5.0:
            return
        # the batch that just arrived is the slow one, so print its dataset
        label = batch[0].get('dataset_label', '?') if isinstance(batch, list) and batch else '?'
        if isinstance(label, (list, tuple)):
            label = label[0] if label else '?'
        print(f"[SLOW DATA Rank {get_rank()}] epoch={epoch} it={it}: {seconds:.2f}s ds={label}", force=True, flush=True)

    def log_all(self, output, step, prefix=""):
        """Log the scalar entries of ``output`` to the trackers."""
        self.accelerator.log({prefix + '/' + k: v for k, v in output.items() if isinstance(v, (int, float))}, step)

    def forward_batch(self, batch):
        imgs = torch.stack([view["img"] for view in batch], dim=1)
        # the query frame is drawn per batch by DynamicBatchSampler (validation: frame 0)
        query_idx = int(batch[0]["query_frame_idx"][0].item()) if "query_frame_idx" in batch[0] else 0
        return self.model(imgs, query_frame_idx=query_idx)

    def build_accelerator(self):
        accelerator_project_config = ProjectConfiguration(
            project_dir=self.cfg.log.output_dir,
            logging_dir=self.cfg.log.output_dir,
        )

        if self.cfg.log.use_wandb:
            log_with = 'wandb'
        elif self.cfg.log.use_tensorboard:
            log_with = 'tensorboard'
        else:
            log_with = None

        mixed_precision = 'no' if self.cfg.train.model_dtype not in ['fp8', 'fp16', 'bf16'] else self.cfg.train.model_dtype

        # dtype of the FSDP mixed-precision policy
        self.weight_dtype = torch.float32
        if mixed_precision == "fp16":
            self.weight_dtype = torch.float16
        elif mixed_precision == "bf16":
            self.weight_dtype = torch.bfloat16

        # dynamic compile
        if self.cfg.train.get("dynamo_backend"):
            if isinstance(self.cfg.train.dynamo_backend, str) and hasattr(
                DynamoBackend, self.cfg.train.dynamo_backend.upper()
            ):
                dynamo_backend = getattr(DynamoBackend, self.cfg.train.dynamo_backend.upper())
            elif isinstance(self.cfg.train.dynamo_backend, DynamoBackend):
                dynamo_backend = self.cfg.train.dynamo_backend
            else:
                print(
                    f"Invalid dynamo_backend {self.cfg.train.dynamo_backend}, using default. Please refer to "
                    "https://huggingface.co/docs/accelerate/v1.2.1/en/package_reference/utilities#accelerate.utils.DynamoBackend for available names."
                )
        else:
            dynamo_backend = DynamoBackend.NO

        print(f"Using dynamo backend: {dynamo_backend}")

        torch._inductor.config.reorder_for_compute_comm_overlap = True

        dynamo_plugin = TorchDynamoPlugin(
            backend=dynamo_backend,
            mode="max-autotune-no-cudagraphs",
            dynamic=self.cfg.train.get("dynamic_compile", True),
        )

        accelerate_config = dict(
            gradient_accumulation_steps=self.cfg.train.gradient_accumulation_steps,
            mixed_precision=mixed_precision,
            log_with=log_with,
            project_config=accelerator_project_config,
            dataloader_config=DataLoaderConfiguration(
                non_blocking=True,
                split_batches=False,
                dispatch_batches=None,
                even_batches=True,
                use_seedable_sampler=False,
            ),
            step_scheduler_with_optimizer=False,             # not to step n_gpus times per step.
            dynamo_plugin=dynamo_plugin,
        )

        # fsdp
        if self.cfg.get("fsdp_plugin"):
            fsdp_plugin_kwargs = {}
            fsdp_plugin_kwargs[
                "mixed_precision_policy"
            ] = torch.distributed.fsdp.MixedPrecision(
                param_dtype=self.weight_dtype,
                reduce_dtype=self.weight_dtype,
                buffer_dtype=self.weight_dtype,
                cast_forward_inputs=True,
                cast_root_forward_inputs=True,
            )

            fsdp_plugin = hydra.utils.instantiate(self.cfg.fsdp_plugin)(**fsdp_plugin_kwargs)
            accelerate_config["fsdp_plugin"] = fsdp_plugin
        else:
            ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=self.cfg.train.find_unused_parameters)
            accelerate_config['kwargs_handlers'] = [ddp_kwargs]

        # longer than NCCL's default 10 min, because shared storage can stall for minutes
        pg_kwargs = InitProcessGroupKwargs(timeout=datetime.timedelta(minutes=20))
        accelerate_config.setdefault('kwargs_handlers', []).append(pg_kwargs)

        accelerator = Accelerator(**accelerate_config)

        self.logger = get_logger(self.cfg, os.path.basename(__file__))

        # print on the main process only
        setup_for_distributed(accelerator.is_main_process)

        self.log_info(accelerator.state)

        if self.cfg.random_seed is not None:
            set_seed(self.cfg.random_seed, device_specific=True)

        self.device = accelerator.device

        self.accelerator = accelerator

    def auto_resume(self):
        if self.cfg.train.resume:
            path = self.cfg.train.resume
        elif os.path.exists(self.cfg.log.ckpt_dir):
            # Get the most recent checkpoint
            dirs = os.listdir(self.cfg.log.ckpt_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint_")]
            dirs = sorted(dirs, key=lambda x: int(x.split("_")[1]))
            path = dirs[-1] if len(dirs) > 0 else None
            if path is not None:
                path = os.path.join(self.cfg.log.ckpt_dir, path)
            gc.collect()
            torch.cuda.empty_cache()
        else:
            path = None

        if path is None and self.cfg.train.get("init_from_ckpt", None):
            # Weight-only initialization: load model weights but not optimizer/scheduler/RNG
            init_path = self.cfg.train.init_from_ckpt
            weight_file = os.path.join(init_path, "pytorch_model.bin")
            if not os.path.exists(weight_file):
                raise FileNotFoundError(f"train.init_from_ckpt: {weight_file} not found")
            self.log_info(f"Initializing model weights from {weight_file} (weight-only, no resume)")
            state_dict = torch.load(weight_file, map_location="cpu", weights_only=False)
            unwrapped_model = self.accelerator.unwrap_model(self.model)
            unwrapped_model.load_state_dict(state_dict)
            self.log_info("Model weights loaded successfully.")
            return 0

        if path is None:
            self.log_info("Checkpoint does not exist. Starting a new training run.")

            start_epoch = 0
        else:
            self.log_info(f"Resuming from checkpoint {path}")
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            self.accelerator.load_state(path)
            # epoch from the folder name checkpoint_N; any other name restarts at epoch 0
            if "checkpoint_" in path:
                checkpoint_name = path.rstrip('/').split('/')[-1]
                start_epoch = int(checkpoint_name.split("checkpoint_")[-1]) + 1
            else:
                start_epoch = 0

        return start_epoch

    def _cleanup_cuda_before_shutdown(self):
        # free GPU memory before shutting down
        gc.collect()
        if not torch.cuda.is_available():
            return

        try:
            torch.cuda.synchronize()
        except RuntimeError as exc:
            self.log_info(f"CUDA synchronize before shutdown failed: {exc}")

        self.log_info(
            "Pre-shutdown CUDA mem (MB): "
            f"allocated={torch.cuda.memory_allocated() / (1024 ** 2):.1f}, "
            f"reserved={torch.cuda.memory_reserved() / (1024 ** 2):.1f}, "
            f"max_allocated={torch.cuda.max_memory_allocated() / (1024 ** 2):.1f}"
        )
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()

    def log_info(self, info):
        if is_logging_process():
            self.logger.info(info)
