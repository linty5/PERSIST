"""Optimizer parameter groups, learning-rate schedule and sampling order.

Author: Tingyu Lin, Computer Vision Lab, TU Wien.
"""

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

BASE_LR = 0.03
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
CLIP_MAX_NORM = 10.0
START_FACTOR = 0.1
MILESTONES = (2, 5, 8)
GAMMA = 0.5
EPOCHS = 10

# Copied from the public training configuration (optim_wrapper.paramwise_cfg.custom_keys).
CUSTOM_KEYS: Dict[str, Dict[str, float]] = {
    "dyn_energy_bias": {"decay_mult": 0.0, "lr_mult": 0.1},
    "log_dyn_energy_scale": {"decay_mult": 0.0, "lr_mult": 0.1},
    "logit_": {"decay_mult": 0.0, "lr_mult": 0.1},
    "seq_siren_cond_proj": {"lr_mult": 0.1},
    "siren": {"lr_mult": 0.1},
    "siren_cond_proj": {"lr_mult": 0.1},
}


def key_order(custom_keys: Dict[str, Dict[str, float]] = CUSTOM_KEYS) -> List[str]:
    """Order in which keys are tried: alphabetical, then stable-sorted by length, longest first."""
    return sorted(sorted(custom_keys.keys()), key=len, reverse=True)


def group_of(name: str, custom_keys: Dict[str, Dict[str, float]] = CUSTOM_KEYS) -> Tuple[Optional[str], float, float]:
    """(matching key or None, learning-rate multiplier, weight-decay multiplier) of one parameter."""
    for key in key_order(custom_keys):
        if key in name:
            cfg = custom_keys[key]
            return key, float(cfg.get("lr_mult", 1.0)), float(cfg.get("decay_mult", 1.0))
    return None, 1.0, 1.0


def param_groups(named_parameters: Iterable, base_lr: float = BASE_LR, weight_decay: float = WEIGHT_DECAY) -> List[dict]:
    """One group per trainable tensor, in the order of ``named_parameters()``."""
    groups = []
    for name, p in named_parameters:
        if not p.requires_grad:
            continue
        key, lr_mult, decay_mult = group_of(name)
        groups.append({"params": [p], "lr": base_lr * lr_mult, "weight_decay": weight_decay * decay_mult,
                       "param_name": name, "matched_key": key})
    return groups


def build_optimizer(model: torch.nn.Module) -> torch.optim.SGD:
    return torch.optim.SGD(param_groups(model.named_parameters()), lr=BASE_LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)


class RecipeSchedule:
    """Learning-rate schedule applied to ``optimizer.param_groups`` in place.

    Call :meth:`step_iter` after every training iteration and :meth:`step_epoch` after every
    training epoch (after the last iteration's ``step_iter``), as MMEngine's hook does.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, iters_per_epoch: int) -> None:
        self.optimizer = optimizer
        self.iters_per_epoch = int(iters_per_epoch)
        self.total_iters = self.iters_per_epoch - 1
        self.global_iter = 0
        self.last_iter = 0
        self.last_epoch = 0
        for g in optimizer.param_groups:
            g.setdefault("initial_lr", g["lr"])
            g["lr"] = g["lr"] * START_FACTOR

    def step_iter(self) -> None:
        self.global_iter += 1
        if self.global_iter < self.iters_per_epoch:
            self.last_iter += 1
            f = 1.0 + (1.0 - START_FACTOR) / (self.total_iters * START_FACTOR + (self.last_iter - 1) * (1.0 - START_FACTOR))
            for g in self.optimizer.param_groups:
                g["lr"] = g["lr"] * f

    def step_epoch(self) -> None:
        self.last_epoch += 1
        if self.last_epoch in MILESTONES:
            for g in self.optimizer.param_groups:
                g["lr"] = g["lr"] * GAMMA ** 1


def epoch_indices(num_samples_total: int, seed: int, epoch: int, world_size: int, rank: int) -> List[int]:
    """Sample indices of one process for one epoch (0-based epoch), as MMEngine's DefaultSampler."""
    g = torch.Generator()
    g.manual_seed(int(seed) + int(epoch))
    indices = torch.randperm(int(num_samples_total), generator=g).tolist()
    per_rank = math.ceil(num_samples_total / world_size)
    total = per_rank * world_size
    indices = (indices * int(total / len(indices) + 1))[:total]
    return indices[rank:total:world_size]


def iters_per_epoch(num_samples_total: int, world_size: int, batch_size: int) -> int:
    """Iterations per epoch per process; the last batch is kept even if it is smaller."""
    return math.ceil(math.ceil(num_samples_total / world_size) / batch_size)


def clip_and_norm(parameters: Sequence[torch.nn.Parameter], max_norm: float = CLIP_MAX_NORM) -> float:
    """Clip the joint gradient norm of all parameters that have a gradient; returns the norm before clipping."""
    params = [p for p in parameters if p.requires_grad and p.grad is not None]
    if not params:
        return 0.0
    return float(torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm, norm_type=2))
