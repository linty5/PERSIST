#!/usr/bin/env python3
"""Build and check the frame index of the training and validation videos.

Author: Tingyu Lin, Computer Vision Lab, TU Wien.
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

from persist_sbd.train import frames as F

ROOT = None
INDEX = None


def _build(key):
    t0 = time.time()
    blank = {"n": 0, "pts": np.zeros(0, np.int64), "key": np.zeros(0, bool), "crc": np.zeros(0, np.uint32),
             "width": 0, "height": 0, "codec": "", "pts_ok": False,
             "error": None, "empty_file": False}
    path = os.path.join(ROOT, key)
    try:
        if os.path.getsize(path) == 0:
            # an empty file is not a decoding error; whether it matters is decided from the annotation (main)
            info = dict(blank, empty_file=True)
        else:
            info = F.build_index(path, threads=1, with_crc=True)
            info["error"] = None
            info["empty_file"] = False
    except Exception as exc:  # report and continue: one broken file must not hide the others
        info = dict(blank, error="%s: %s" % (type(exc).__name__, exc))
    info["seconds"] = time.time() - t0
    return key, info


def _verify(task):
    key, start = task
    pts, keypos, pts_ok = INDEX.video(key)
    want = INDEX.video_crc(key)[start:start + 64]
    t0 = time.time()
    try:
        got, padded = F.read_window(os.path.join(ROOT, key), pts, keypos, pts_ok, start, 64, threads=1, want_crc=True)
        got = np.asarray(got[:len(want)], dtype=np.uint32)
        ok = len(got) == len(want) and bool((got == want).all())
        err = None if ok else "checksums differ"
    except Exception as exc:
        ok, padded, err = False, 0, "%s: %s" % (type(exc).__name__, exc)
    return key, start, ok, padded, err, time.time() - t0


def main():
    global ROOT, INDEX
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ann", action="append", required=True)
    ap.add_argument("--out-index", required=True)
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--verify", choices=["none", "sample", "all"], default="sample")
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (for a trial run)")
    a = ap.parse_args()
    ROOT = a.root
    ann = {}
    for p in a.ann:
        with open(p) as f:
            for k, v in json.load(f).items():
                ann[k] = int(v["frame_num"])
    keys = list(ann)
    if a.limit:
        keys = keys[:a.limit]
    rep = {"n_videos": len(keys), "workers": a.workers, "root": ROOT}

    t0 = time.time()
    infos = {}
    workers = mp.get_context("fork")
    with workers.Pool(a.workers) as pool:
        for i, (key, info) in enumerate(pool.imap_unordered(_build, keys, chunksize=2)):
            infos[key] = info
            if (i + 1) % 500 == 0:
                print("indexed %d of %d videos, %.0f s" % (i + 1, len(keys), time.time() - t0), flush=True)
    ordered = [infos[k] for k in keys]
    index = F.FrameIndex.from_infos(keys, ordered)
    index.save(a.out_index)
    wall = time.time() - t0
    n_frames = int(index.counts.sum())
    cpu_s = sum(i["seconds"] for i in ordered)
    diff = [[k, ann[k], int(infos[k]["n"])] for k in keys if infos[k]["n"] != ann[k]]
    need = [k for k in keys if infos[k]["n"] < (((ann[k] - 64) // 16) * 16 + 64 if ann[k] >= 64 else 0)]
    key_gaps = [np.diff(np.flatnonzero(i["key"])) for i in ordered if i["key"].sum() > 1]
    gaps = np.concatenate(key_gaps) if key_gaps else np.zeros(0)
    sizes = {}
    for i in ordered:
        s = "%dx%d" % (i["width"], i["height"])
        sizes[s] = sizes.get(s, 0) + 1
    rep["index"] = {
        "n_total": len(keys), "n_checked": len(keys),
        "n_count_equal_annotation": len(keys) - len(diff),
        "count_differs": diff[:200], "n_count_differs": len(diff),
        "count_diff_histogram": {str(d): int(c) for d, c in zip(*np.unique([x[2] - x[1] for x in diff], return_counts=True))} if diff else {},
        "n_fewer_frames_than_scored_span": len(need), "fewer_than_scored_span": need[:50],
        "n_errors": sum(1 for i in ordered if i["error"]), "errors": [[k, infos[k]["error"]] for k in keys if infos[k]["error"]][:50],
        # empty files: harmless when the annotation gives them fewer than 64 frames (no window is ever read from them)
        "empty_files": [[k, ann[k]] for k in keys if infos[k]["empty_file"]][:50],
        "n_empty_files": sum(1 for i in ordered if i["empty_file"]),
        "n_empty_files_with_windows": sum(1 for k in keys if infos[k]["empty_file"] and ann[k] >= 64),
        "n_timestamps_unusable": int((~index.pts_ok).sum()),
        "timestamps_unusable": [k for k in keys if not infos[k]["pts_ok"]][:50],
        "n_first_frame_not_key": sum(1 for i in ordered if i["n"] and not i["key"][0]),
        "frames_decoded": n_frames, "frames_annotated": int(sum(ann[k] for k in keys)),
        "wall_seconds": round(wall, 1), "cpu_seconds": round(cpu_s, 1),
        "frames_per_cpu_second": round(n_frames / max(cpu_s, 1e-9), 1),
        "key_frame_gap": {"median": float(np.median(gaps)) if len(gaps) else None,
                          "p95": float(np.percentile(gaps, 95)) if len(gaps) else None,
                          "max": int(gaps.max()) if len(gaps) else None},
        "frame_sizes_top": dict(sorted(sizes.items(), key=lambda kv: -kv[1])[:12]),
        "codecs": {c: sum(1 for i in ordered if i["codec"] == c) for c in sorted(set(i["codec"] for i in ordered))},
        "compare_fn": "decoded frame count (PyAV, sequential) == annotation frame_num, every video",
    }
    print("INDEX " + json.dumps({k: rep["index"][k] for k in (
        "n_total", "n_count_equal_annotation", "n_count_differs", "count_diff_histogram", "n_fewer_frames_than_scored_span",
        "n_errors", "n_empty_files", "n_empty_files_with_windows", "n_timestamps_unusable", "frames_decoded", "wall_seconds",
        "frames_per_cpu_second", "key_frame_gap")}), flush=True)

    if a.verify != "none":
        INDEX = F.FrameIndex.load(a.out_index, with_crc=True)
        tasks = []
        for k in keys:
            n = min(ann[k], INDEX.count(k))
            if n < 64:
                continue
            last = ((n - 64) // 64) * 64
            if a.verify == "sample":
                starts = sorted(set([0, (last // 128) * 64, last]))
            else:
                starts = list(range(0, last + 1, 64))
            tasks.extend((k, s) for s in starts)
        t0 = time.time()
        bad, n_ok, padded, secs = [], 0, 0, []
        with workers.Pool(a.workers) as pool:
            for i, (key, start, ok, pad, err, dt) in enumerate(pool.imap_unordered(_verify, tasks, chunksize=8)):
                n_ok += int(ok)
                padded += int(pad > 0)
                secs.append(dt)
                if not ok and len(bad) < 200:
                    bad.append([key, start, err])
                if (i + 1) % 20000 == 0:
                    print("verified %d of %d windows, %.0f s" % (i + 1, len(tasks), time.time() - t0), flush=True)
        secs = np.asarray(secs)
        rep["random_access"] = {
            "mode": a.verify, "n_total": len(tasks), "n_checked": len(tasks), "n_equal": n_ok,
            "n_bad": len(tasks) - n_ok, "bad": bad, "bad_videos": sorted(set(b[0] for b in bad))[:100],
            "wall_seconds": round(time.time() - t0, 1),
            "seconds_per_window": {"median": float(np.median(secs)), "p95": float(np.percentile(secs, 95)), "max": float(secs.max()),
                                   "mean": float(secs.mean())} if len(secs) else {},
            "compare_fn": "checksum of each of the 64 decoded pictures read by seeking == checksum from the sequential pass",
        }
        print("RANDOM_ACCESS " + json.dumps({k: rep["random_access"][k] for k in (
            "mode", "n_total", "n_checked", "n_equal", "n_bad", "wall_seconds", "seconds_per_window")}), flush=True)
    with open(a.out_report, "w") as f:
        json.dump(rep, f, indent=1)
    ok = (rep["index"]["n_errors"] == 0 and rep["index"]["n_empty_files_with_windows"] == 0
          and (a.verify == "none" or rep["random_access"]["n_bad"] == 0))
    print("FRAME_INDEX_OK" if ok else "FRAME_INDEX_HAS_ISSUES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
