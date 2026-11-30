"""Transition-level validation using the PERSIST matching rule.

Author: Tingyu Lin, Computer Vision Lab, TU Wien.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np

# The 42 thresholds of the training configuration (val_evaluator.thresholds).
VAL_THRESHOLDS: Tuple[float, ...] = tuple(
    [round(0.02 * i, 2) for i in range(1, 32)] + [0.65, 0.68, 0.71, 0.74, 0.77, 0.8, 0.83, 0.86, 0.89, 0.92, 0.95]
)
TOLERANCE = 2


def predictions_to_scenes(predictions: np.ndarray) -> np.ndarray:
    """Convert a binary frame array to scenes using the SBDMetric boundary rule."""
    p = np.asarray(predictions).astype(np.int8).reshape(-1)
    n = len(p)
    if n == 0:
        return np.array([[0, -1]], dtype=np.int32)
    d = np.diff(p)
    rises = np.flatnonzero(d == 1) + 1      # previous 0, current 1 (index >= 1)
    falls = np.flatnonzero(d == -1) + 1     # previous 1, current 0: a new scene starts here
    # A run of zeros starts at frame 0 (if the video starts with 0) or at a fall. Runs of zeros and ones
    # alternate, so the k-th rise closes the k-th run of zeros; a leading run of ones opens no scene. If the
    # video ends with 0 there is one more run of zeros than rises and it is closed by the last frame.
    starts = np.concatenate([[0], falls]) if p[0] == 0 else falls
    scenes = []
    k = len(rises)
    if k:
        scenes.append(np.stack([starts[:k], rises], axis=1))
    if p[-1] == 0:
        scenes.append(np.array([[starts[-1], n - 1]]))
    if not scenes:
        return np.array([[0, n - 1]], dtype=np.int32)
    return np.concatenate(scenes, axis=0).astype(np.int32)


def transitions_to_scenes(transitions: Sequence[Sequence[int]], n_frames: int) -> np.ndarray:
    """Copy of SBDMetric._transitions_to_scenes."""
    if n_frames <= 0:
        raise ValueError("n_frames must be > 0")
    if not transitions:
        return np.array([[0, n_frames - 1]], dtype=np.int32)
    transitions = sorted(transitions, key=lambda x: x[0])
    scenes = []
    cur_start = 0
    for s, e in transitions:
        s = int(s)
        e = int(e)
        s = max(0, min(s, n_frames - 1))
        e = max(0, min(e, n_frames))
        if cur_start <= s:
            scenes.append([cur_start, s])
        cur_start = e
    if cur_start <= n_frames - 1:
        scenes.append([cur_start, n_frames - 1])
    return np.asarray(scenes, dtype=np.int32)


def evaluate_scenes(gt_scenes: np.ndarray, pred_scenes: np.ndarray, n_frames_miss_tolerance: int = TOLERANCE) -> Tuple[int, int, int]:
    """Copy of SBDMetric._evaluate_scenes: (true positives, false positives, false negatives)."""
    shift = n_frames_miss_tolerance / 2.0
    gt_scenes = gt_scenes.astype(np.float32) + np.array([[-0.5 + shift, 0.5 - shift]])
    pred_scenes = pred_scenes.astype(np.float32) + np.array([[-0.5 + shift, 0.5 - shift]])
    gt_trans = np.stack([gt_scenes[:-1, 1], gt_scenes[1:, 0]], 1)
    pred_trans = np.stack([pred_scenes[:-1, 1], pred_scenes[1:, 0]], 1)
    i, j = 0, 0
    tp, fp, fn = 0, 0, 0
    while i < len(gt_trans) or j < len(pred_trans):
        if j == len(pred_trans):
            fn += 1
            i += 1
        elif i == len(gt_trans):
            fp += 1
            j += 1
        elif pred_trans[j, 1] < gt_trans[i, 0]:
            fp += 1
            j += 1
        elif pred_trans[j, 0] > gt_trans[i, 1]:
            fn += 1
            i += 1
        else:
            i += 1
            j += 1
            tp += 1
    return int(tp), int(fp), int(fn)


def score_video(probs: np.ndarray, transitions: Sequence[Sequence[int]], threshold: float) -> Tuple[int, int, int]:
    """TP, FP, FN of one video at one threshold; ``probs`` already has the scored length F."""
    pred = predictions_to_scenes((np.asarray(probs).reshape(-1) >= threshold).astype(np.uint8))
    gt = transitions_to_scenes([[int(s), int(e)] for s, e in transitions], n_frames=len(probs))
    return evaluate_scenes(gt, pred, TOLERANCE)


def f1_from_counts(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"f1": f1, "precision": p, "recall": r, "tp": int(tp), "fp": int(fp), "fn": int(fn)}


def sweep(probs_by_video: Dict[str, np.ndarray], transitions_by_video: Dict[str, Sequence[Sequence[int]]],
          thresholds: Sequence[float] = VAL_THRESHOLDS) -> List[Dict[str, float]]:
    """Counts summed over videos for every threshold (the research protocol)."""
    rows = []
    for th in thresholds:
        tp = fp = fn = 0
        for vid, probs in probs_by_video.items():
            a, b, c = score_video(probs, transitions_by_video[vid], th)
            tp, fp, fn = tp + a, fp + b, fn + c
        row = f1_from_counts(tp, fp, fn)
        row["threshold"] = float(th)
        rows.append(row)
    return rows


def best_row(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Row with the highest F1; the first one wins a tie (thresholds in ascending order)."""
    best = rows[0]
    for row in rows[1:]:
        if row["f1"] > best["f1"]:
            best = row
    return best
