import inspect
import math

import torch.optim.lr_scheduler as lr_scheduler
from omegaconf import OmegaConf


class WSDLR(lr_scheduler.LambdaLR):
    """
    Warmup -> constant -> cosine decay to ``lr / final_div_factor`` (``decay_start < 0``: never decay).

    Only the tail depends on ``total_steps``, so ``num_epoch`` can change on resume without changing the LR
    already served. A LambdaLR because its state_dict drops the lambda: a resume rebuilds it from the config.
    """

    def __init__(
        self,
        optimizer,
        total_steps,
        warmup_steps=0,
        warmup_scale=1e-3,
        decay_start=-1,
        final_div_factor=1e5,
        last_epoch=-1,
        verbose=False,
    ):
        decay_start = total_steps if decay_start is None or decay_start < 0 else min(decay_start, total_steps)
        decay_steps = max(total_steps - decay_start, 0)
        min_scale = 1.0 / final_div_factor

        def warmup_stable_decay(s):
            if s < warmup_steps:
                return warmup_scale + (1.0 - warmup_scale) * s / warmup_steps
            if decay_steps <= 0 or s < decay_start:
                return 1.0
            p = min((s - decay_start) / decay_steps, 1.0)
            return min_scale + (1.0 - min_scale) * 0.5 * (1.0 + math.cos(math.pi * p))

        super().__init__(
            optimizer=optimizer,
            lr_lambda=warmup_stable_decay,
            last_epoch=last_epoch,
            verbose=verbose,
        )


SCHEDULERS = {"WSDLR": WSDLR}


def build_scheduler(cfg, optimizer):
    cfg_ = OmegaConf.to_container(cfg, resolve=True)
    scheduler_cls = SCHEDULERS[cfg_.pop("type")]
    # drop the settings this scheduler does not take, and print them
    accepted = set(inspect.signature(scheduler_cls.__init__).parameters)
    for key in sorted(k for k in cfg_ if k not in accepted):
        print(f"[build_scheduler] {scheduler_cls.__name__} does not accept '{key}={cfg_[key]}' -- DROPPED")
        cfg_.pop(key)
    return scheduler_cls(optimizer=optimizer, **cfg_)
