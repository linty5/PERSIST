#!/usr/bin/env python3
"""Validate training checkpoints and export selected weights.

Author: Tingyu Lin, Computer Vision Lab, TU Wien.
"""

import argparse
import glob
import json
import multiprocessing as mp
import os
import shutil
import sys
import time

import numpy as np
import torch

from persist_sbd.train import metric as M
from persist_sbd.train import windows as W

CLIP, STRIDE, KEEP = 64, 16, 16
CENTRE = (CLIP - KEEP) // 2
CHUNK = 512


def weight_files(a):
    files = list(a.weights or [])
    if a.weights_dir:
        files += sorted(glob.glob(os.path.join(a.weights_dir, "epoch_*.safetensors")))
    assert files, "no weights given"
    return files


class ValChunks(torch.utils.data.IterableDataset):
    """Frames of the validation videos of one process, in chunks; one worker decodes one video at a time."""

    def __init__(self, videos, root):
        super().__init__()
        self.videos = videos    # list of (position, key, scored_frames)
        self.root = root

    def __iter__(self):
        import cv2
        from persist_sbd.train import frames as F
        from persist_sbd.video import preprocess
        cv2.setNumThreads(0)
        torch.set_num_threads(1)
        info = torch.utils.data.get_worker_info()
        mine = self.videos if info is None else self.videos[info.id::info.num_workers]
        for pos, key, n_scored in mine:
            f, container, stream = F._open(os.path.join(self.root, key), 1)
            buf, done, c0, last = [], 0, 0, None
            try:
                for frame in container.decode(stream):
                    last = preprocess(frame.to_ndarray(format="rgb24"))
                    buf.append(last)
                    done += 1
                    if len(buf) == CHUNK or done == n_scored:
                        yield pos, c0, torch.from_numpy(np.stack(buf)), done == n_scored, 0
                        c0, buf = done, []
                    if done == n_scored:
                        break
            finally:
                container.close()
                f.close()
            if done < n_scored:
                # fewer decoded frames than the annotation: repeat the last frame (counted in the report)
                if last is None:
                    raise RuntimeError("no frame decoded from %s" % key)
                padded = n_scored - done
                buf.extend([last] * padded)
                yield pos, c0, torch.from_numpy(np.stack(buf)), True, padded


def infer(a):
    from safetensors.torch import load_file
    from persist_sbd.model import PERSIST
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank) if a.device == "cuda" else torch.device("cpu")
    files = weight_files(a)
    cfg_files = [a.model_config] * len(files)
    with open(a.model_config) as f:
        cfg = json.load(f)["model"]
    models = []
    for p in files:
        m = PERSIST(cfg)
        m.load_state_dict(load_file(p), strict=True)
        models.append(m.to(device).eval())
    ann = W.load_annotations(a.ann)
    todo = []
    for pos, (key, frame_num, _, _) in enumerate(ann):
        n_scored = W.last_scored_frame_count(frame_num, CLIP, STRIDE)
        if n_scored > 0:
            todo.append((pos, key, n_scored))
    # longest videos first, dealt round-robin, so that the processes finish at about the same time
    todo.sort(key=lambda t: -t[2])
    mine = todo[rank::world]
    loader = torch.utils.data.DataLoader(ValChunks(mine, a.video_root), batch_size=None, num_workers=a.workers,
                                         prefetch_factor=2 if a.workers else None)
    probs = {pos: np.zeros((len(models), n), np.float32) for pos, _, n in mine}
    carry = {}
    padded = {}
    t0 = time.time()
    n_windows = 0
    with torch.no_grad():
        for pos, c0, chunk, last, pad in loader:
            pos, c0 = int(pos), int(c0)
            chunk = chunk.to(device)
            base, prev = carry.pop(pos, (0, None))
            frames = chunk if prev is None else torch.cat([prev, chunk], 0)
            assert base + (0 if prev is None else prev.shape[0]) == c0, "chunks of a video arrived out of order"
            n_have = frames.shape[0]
            n_win = (n_have - CLIP) // STRIDE + 1 if n_have >= CLIP else 0
            if n_win > 0:
                wins = frames.unfold(0, CLIP, STRIDE)            # [n_win, 112, 112, 3, 64]
                for b0 in range(0, n_win, a.batch_windows):
                    clips = wins[b0:b0 + a.batch_windows].permute(0, 3, 4, 1, 2).contiguous()   # [B, 3, 64, 112, 112]
                    for mi, m in enumerate(models):
                        out = m(clips)["probs"].float().reshape(clips.shape[0], -1)[:, CENTRE:CENTRE + KEEP].cpu().numpy()
                        for j in range(out.shape[0]):
                            s = base + (b0 + j) * STRIDE
                            probs[pos][mi, s + CENTRE:s + CENTRE + KEEP] = out[j]
                    n_windows += clips.shape[0]
                keep_from = n_win * STRIDE
            else:
                keep_from = 0
            if last:
                if pad:
                    padded[pos] = int(pad)
            else:
                carry[pos] = (base + keep_from, frames[keep_from:].clone())
    assert not carry, "videos without a last chunk: %r" % (list(carry)[:5],)
    out = {"v%d" % pos: probs[pos] for pos in probs}
    np.savez(os.path.join(a.out, "val_probs_rank%d.npz" % rank), **out)
    meta = {"rank": rank, "world": world, "weights": files, "model_configs": cfg_files, "videos": len(mine), "windows": n_windows,
            "frames_scored": int(sum(n for _, _, n in mine)), "seconds": round(time.time() - t0, 1),
            "videos_with_repeated_last_frame": {ann[p][0]: n for p, n in padded.items()},
            "gpu": torch.cuda.get_device_name(local_rank) if a.device == "cuda" else "cpu", "torch": torch.__version__}
    with open(os.path.join(a.out, "val_meta_rank%d.json" % rank), "w") as f:
        json.dump(meta, f, indent=1)
    print("rank %d: %d videos, %d windows, %d weights, %.0f s" % (rank, len(mine), n_windows, len(models), meta["seconds"]), flush=True)
    return 0


_SCORE = {}


def _sweep_one(ci):
    probs = {k: v[ci] for k, v in _SCORE["probs"].items()}
    return ci, M.sweep(probs, _SCORE["trans"], M.VAL_THRESHOLDS)


def score(a):
    files = weight_files(a)
    ann = W.load_annotations(a.ann)
    metas = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.out, "val_meta_rank*.json")))]
    assert metas and all(m["weights"] == files for m in metas), "inference files do not match the given weights"
    assert len(metas) == metas[0]["world"], "inference results of some processes are missing"
    assert all(m["model_configs"] == [a.model_config] * len(files) for m in metas), "validation model config does not match"
    probs = {}
    for p in sorted(glob.glob(os.path.join(a.out, "val_probs_rank*.npz"))):
        z = np.load(p)
        for name in z.files:
            probs[ann[int(name[1:])][0]] = z[name]
    expected = [k for k, n, _, _ in ann if W.last_scored_frame_count(n, CLIP, STRIDE) > 0]
    assert sorted(probs) == sorted(expected), "videos scored: %d, expected %d" % (len(probs), len(expected))
    trans = {k: [list(t) for t in (ast + gst)] for k, _, ast, gst in ann}
    _SCORE["probs"], _SCORE["trans"] = probs, trans
    with mp.get_context("fork").Pool(min(len(files), max(1, a.workers))) as pool:
        tables = dict(pool.map(_sweep_one, range(len(files))))
    rows = []
    best = None
    for ci, path in enumerate(files):
        table = tables[ci]
        top = M.best_row(table)
        fix = [r for r in table if abs(r["threshold"] - 0.5) < 1e-9][0]
        gts = sorted(set(r["tp"] + r["fn"] for r in table))
        row = {"weights": path, "name": os.path.basename(path), "best_f1": top["f1"], "best_threshold": top["threshold"],
               "f1_at_0.5": fix["f1"], "tp_at_0.5": fix["tp"], "fp_at_0.5": fix["fp"], "fn_at_0.5": fix["fn"],
               "precision_at_0.5": fix["precision"], "recall_at_0.5": fix["recall"],
               "annotated_transitions_counted": gts, "table": table}
        rows.append(row)
        if best is None or row["best_f1"] > rows[best]["best_f1"]:
            best = ci
        print("%-28s best F1 %.4f at %.2f | at 0.50: F1 %.4f TP %d FP %d FN %d | transitions counted %s" % (
            row["name"], row["best_f1"], row["best_threshold"], row["f1_at_0.5"], row["tp_at_0.5"], row["fp_at_0.5"],
            row["fn_at_0.5"], gts), flush=True)
    sel = {"selected": rows[best]["name"], "selected_index": best, "selected_f1": rows[best]["best_f1"],
           "selected_threshold": rows[best]["best_threshold"],
           "rule": "highest F1 over the 42 validation thresholds; a later epoch replaces an earlier one only if strictly higher",
           "videos": len(probs), "frames_scored": int(sum(v.shape[1] for v in probs.values())),
           "videos_with_repeated_last_frame": {k: v for m in metas for k, v in m["videos_with_repeated_last_frame"].items()},
           "inference_seconds_per_process": [m["seconds"] for m in metas], "gpu": metas[0]["gpu"],
           "epochs": rows}
    with open(os.path.join(a.out, "selection.json"), "w") as f:
        json.dump(sel, f, indent=1)
    if a.export:
        os.makedirs(a.export, exist_ok=True)
        with open(a.model_config) as f:
            cfg = json.load(f)
        # same field names as the released config.json: validation_threshold, epoch, seed
        cfg["validation_threshold"] = rows[best]["best_threshold"]
        cfg["selected_weights"] = rows[best]["name"]
        digits = "".join(ch for ch in rows[best]["name"].split(".")[0] if ch.isdigit())
        if rows[best]["name"].startswith("epoch_") and digits:
            cfg["epoch"] = int(digits)
        else:
            cfg.pop("epoch", None)
        if a.seed is not None:
            cfg["seed"] = a.seed
        with open(os.path.join(a.export, "config.json"), "w") as f:
            json.dump(cfg, f, indent=1)
        shutil.copyfile(rows[best]["weights"], os.path.join(a.export, "model.safetensors"))
    print("SELECTED %s F1 %.4f threshold %.2f" % (sel["selected"], sel["selected_f1"], sel["selected_threshold"]))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["infer", "score"])
    ap.add_argument("--ann", required=True)
    ap.add_argument("--video-root", default="")
    ap.add_argument("--model-config", required=True, help="config.json of the weights (the exported config is based on it)")
    ap.add_argument("--weights-dir", default="")
    ap.add_argument("--weights", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-windows", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="cpu only for small dry runs")
    ap.add_argument("--export", default="")
    ap.add_argument("--seed", type=int, help="training seed to record in the exported configuration")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    return infer(a) if a.mode == "infer" else score(a)


if __name__ == "__main__":
    sys.exit(main())
