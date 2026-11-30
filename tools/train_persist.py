#!/usr/bin/env python3
"""Train PERSIST with PyTorch distributed data parallel.

Author: Tingyu Lin, Computer Vision Lab, TU Wien.
"""

import argparse
import collections
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from persist_sbd.model import PERSIST
from persist_sbd.train import data as D
from persist_sbd.train import optim as O


class TrainStep(torch.nn.Module):
    """Forward pass that returns the loss dictionary (wrapped by DistributedDataParallel)."""

    def __init__(self, model: PERSIST) -> None:
        super().__init__()
        self.model = model

    def forward(self, clips: torch.Tensor, labels: torch.Tensor):
        x = clips.float() / 255.0
        feats = self.model.backbone(x)
        samples = [SimpleNamespace(gt_labels=labels[b, 0], gt_start=labels[b, 1], gt_end=labels[b, 2], gt_soft=labels[b, 3])
                   for b in range(labels.shape[0])]
        losses = self.model.cls_head.loss(feats, samples)
        return {k: (v.mean() if torch.is_tensor(v) else torch.as_tensor(float(v), device=clips.device)) for k, v in losses.items()}


def _bce_with_logits(score: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MMAction2's BCELossWithLogits with its defaults (no class weight, loss_weight 1, mean)."""
    return torch.nn.functional.binary_cross_entropy_with_logits(score, target)


def attach_training_losses(model: PERSIST) -> None:
    """Attach the configured auxiliary loss."""
    head = model.cls_head
    if getattr(head, "use_many_hot_targets", False) and getattr(head, "loss_many_hot", None) is None:
        head.loss_many_hot = _bce_with_logits


def sync_buffers(module: torch.nn.Module, world: int) -> None:
    """Average every buffer over the processes (MMEngine SyncBuffersHook at the end of an epoch)."""
    bufs = [b for b in module.buffers()]
    if not bufs or world == 1:
        return
    flat = torch.cat([b.detach().flatten().to(torch.float32) for b in bufs])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(world)
    pos = 0
    for b in bufs:
        n = b.numel()
        b.detach().copy_(flat[pos:pos + n].reshape(b.shape).to(b.dtype))
        pos += n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--video-root", required=True)
    ap.add_argument("--frame-index", required=True)
    ap.add_argument("--model-config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--batch", type=int, default=56)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--log-interval", type=int, default=10)
    a = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    main_proc = rank == 0
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group(backend="nccl")
    import cv2
    cv2.setNumThreads(0)

    # Same seed in every process, as in the research run (no per-process offset).
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    order = tuple(int(x) for x in np.random.RandomState(a.seed).permutation(4))

    with open(a.model_config) as f:
        model_cfg = json.load(f)["model"]
    model = PERSIST(model_cfg)
    attach_training_losses(model)
    model.to(device)
    step = TrainStep(model)
    if world > 1:
        net = torch.nn.parallel.DistributedDataParallel(step, device_ids=[local_rank], find_unused_parameters=True)
    else:
        net = step
    optimizer = O.build_optimizer(model)

    ds = D.TrainClips(a.ann, a.video_root, a.frame_index, order, a.seed)
    n = len(ds)
    if not n:
        ap.error("the training annotations contain no complete windows")
    e_iters = O.iters_per_epoch(n, world, a.batch)
    sched = O.RecipeSchedule(optimizer, e_iters)
    os.makedirs(os.path.join(a.out, "weights"), exist_ok=True) if main_proc else None
    log_path = os.path.join(a.out, "train_log.jsonl")

    def say(msg: str) -> None:
        if main_proc:
            print(time.strftime("%m/%d %H:%M:%S"), msg, flush=True)

    def save_weights(k: int) -> str:
        from safetensors.torch import save_file
        state = {kk: v.detach().cpu().contiguous() for kk, v in model.state_dict().items()}
        path = os.path.join(a.out, "weights", "epoch_%02d.safetensors" % k)
        save_file(state, path + ".tmp")
        os.replace(path + ".tmp", path)
        return path

    say("seed %d windows %d processes %d batch %d iterations/epoch %d workers/process %d" % (
        a.seed, n, world, a.batch, e_iters, a.workers))
    say("torch %s cuda %s gpu %s tf32 matmul %s cudnn %s benchmark %s" % (
        torch.__version__, torch.version.cuda, torch.cuda.get_device_name(local_rank),
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark))
    params = list(model.parameters())
    smooth = collections.defaultdict(lambda: collections.deque(maxlen=20))
    padded_total = 0
    t_run = time.time()
    done_iters = 0
    epoch_times = []
    for epoch in range(O.EPOCHS):
        model.cls_head.set_epoch(epoch + 1)
        ds.epoch = epoch
        idx = O.epoch_indices(n, a.seed, epoch, world, rank)
        loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, sampler=idx, num_workers=a.workers, pin_memory=True,
                                             drop_last=False, worker_init_fn=D.worker_init,
                                             prefetch_factor=4 if a.workers else None, persistent_workers=False)
        net.train()
        t_epoch = time.time()
        t0 = time.time()
        for it, (clips, labels, _, padded) in enumerate(loader):
            t_data = time.time() - t0
            clips = clips.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            losses = net(clips, labels)
            total = sum(v for k, v in losses.items() if "loss" in k)
            if not torch.isfinite(total):
                say("Non-finite loss at epoch %d iteration %d: %s" % (epoch + 1, it + 1, {k: float(v) for k, v in losses.items()}))
                return 5
            total.backward()
            grad_norm = O.clip_and_norm(params)
            lr_used = optimizer.param_groups[0]["lr"]
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            sched.step_iter()
            done_iters += 1
            padded_total += int(padded.sum())
            if main_proc:
                vals = {k: float(v.detach()) for k, v in losses.items()}
                vals["loss"] = float(total.detach())
                vals["grad_norm"] = grad_norm
                vals["time"] = time.time() - t0
                vals["data_time"] = t_data
                for k, v in vals.items():
                    smooth[k].append(v)
                if (it + 1) % a.log_interval == 0 or it + 1 == e_iters:
                    row = {"epoch": epoch + 1, "iter": it + 1, "iters": e_iters, "lr": lr_used,
                           "memory_MB": int(torch.cuda.max_memory_allocated(device) / 2 ** 20)}
                    row.update({k: sum(q) / len(q) for k, q in smooth.items()})
                    with open(log_path, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    if (it + 1) % (a.log_interval * 5) == 0 or it + 1 == e_iters or it + 1 <= 20:
                        say("Epoch [%d][%d/%d] lr %.4e time %.3f data %.3f mem %d grad_norm %.4f loss %.4f cls %.4f siren_cls %.4f dyn %.4f" % (
                            epoch + 1, it + 1, e_iters, lr_used, row["time"], row["data_time"], row["memory_MB"], row["grad_norm"],
                            row["loss"], row.get("loss_cls", float("nan")), row.get("loss_siren_cls", float("nan")),
                            row.get("loss_dyn_energy", float("nan"))))
            t0 = time.time()
        del loader
        epoch_times.append(time.time() - t_epoch)
        sched.step_epoch()
        sync_buffers(model, world)
        if main_proc:
            save_weights(epoch + 1)
            say("epoch %d finished in %.1f min, weights saved" % (epoch + 1, epoch_times[-1] / 60))

    if main_proc:
        res = {
            "status": "TRAINED", "seed": a.seed, "color_order": list(order),
            "epochs_done": len(epoch_times), "iterations_done": done_iters,
            "iterations_per_epoch": e_iters, "windows": n, "processes": world, "batch": a.batch,
            "model_config": a.model_config, "gpu": torch.cuda.get_device_name(local_rank),
            "torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__, "cv2": cv2.__version__,
            "seconds": round(time.time() - t_run, 1), "epoch_minutes": [round(t / 60, 2) for t in epoch_times],
            "max_memory_MB_process0": int(torch.cuda.max_memory_allocated(device) / 2 ** 20),
            "frames_repeated_at_video_end_process0": padded_total,
        }
        with open(os.path.join(a.out, "result.json"), "w") as f:
            json.dump(res, f, indent=1)
        say("RESULT " + json.dumps(res))
        open(os.path.join(a.out, "done"), "w").close()
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
