"""Sliding-window enumeration and transition labels for training and validation.

Author: Tingyu Lin, Computer Vision Lab, TU Wien.
"""

import json
from bisect import bisect_left
from typing import Dict, List, Sequence, Tuple

import numpy as np

# A gradual transition farther than this many frames from a window cannot change a
# label inside it (see the module docstring). 200 leaves a margin over the exact 177.
SOFT_REACH = 200


def _sigmoid_ramp(x: np.ndarray, k: float) -> np.ndarray:
    # Far from the transition exp() overflows to inf in float32 and the ramp becomes exactly 0, as in the
    # research code; only the warning is silenced, the values are the same.
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-x / max(float(k), 1e-6)))


def _clamp_int(x: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, x))


def normalize_transitions(
    frame_num: int,
    ast_list: Sequence[Sequence[int]],
    gst_list: Sequence[Sequence[int]],
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Clamp transitions to the video and drop those with ``e <= s`` (research behaviour)."""
    max_idx = frame_num - 1
    ast_pairs: List[Tuple[int, int]] = []
    gst_pairs: List[Tuple[int, int]] = []
    for s, e in ast_list:
        s = _clamp_int(int(s), 0, max_idx)
        e = _clamp_int(int(e), 0, max_idx)
        if e <= s:
            continue
        ast_pairs.append((s, e))
    for s, e in gst_list:
        s = _clamp_int(int(s), 0, max_idx)
        e = _clamp_int(int(e), 0, max_idx)
        if e <= s:
            continue
        gst_pairs.append((s, e))
    return ast_pairs, gst_pairs


def build_clip_labels(
    frame_num: int,
    ast_list: Sequence[Sequence[int]],
    gst_list: Sequence[Sequence[int]],
    clip_start: int,
    clip_end: int,
    boundary_half_width: int = 2,
    soft_edge_k: float = 2.0,
) -> Dict[str, np.ndarray]:
    """Labels of one window. Copy of ``_build_clip_labels_s_e_0based`` of the research code."""
    assert 0 <= clip_start <= clip_end < frame_num
    L = clip_end - clip_start + 1
    gt = np.zeros(L, dtype=np.float32)
    gt_start = np.zeros(L, dtype=np.float32)
    gt_end = np.zeros(L, dtype=np.float32)
    gt_soft = np.zeros(L, dtype=np.float32)

    ast_pairs, gst_pairs = normalize_transitions(frame_num, ast_list, gst_list)

    def _mark_window(arr: np.ndarray, center_0based: int) -> None:
        s0 = _clamp_int(center_0based - boundary_half_width, 0, frame_num - 1)
        e0 = _clamp_int(center_0based + boundary_half_width, 0, frame_num - 1)
        s_int = max(s0, clip_start)
        e_int = min(e0, clip_end)
        if e_int >= s_int:
            arr[s_int - clip_start : e_int - clip_start + 1] = 1.0

    t_all = np.arange(clip_start, clip_end + 1, dtype=np.float32)

    for s, e in gst_pairs:
        inner_s = s + 1
        inner_e = e - 1
        if inner_e >= inner_s:
            s_int = max(inner_s, clip_start)
            e_int = min(inner_e, clip_end)
            if e_int >= s_int:
                gt[s_int - clip_start : e_int - clip_start + 1] = 1.0
            left = _sigmoid_ramp(t_all - float(inner_s), soft_edge_k)
            right = _sigmoid_ramp(float(inner_e) - t_all, soft_edge_k)
            seg_soft = left * right
            gt_soft = np.maximum(gt_soft, seg_soft.astype(np.float32))
        _mark_window(gt_start, s)
        _mark_window(gt_end, e)

    for s, e in ast_pairs:
        _mark_window(gt, s)
        _mark_window(gt, e)
        _mark_window(gt_start, s)
        _mark_window(gt_end, e)
        _mark_window(gt_soft, s)
        _mark_window(gt_soft, e)

    gt_soft = np.maximum(gt_soft, gt)
    return dict(
        gt_labels=gt.astype(np.float32),
        gt_start=gt_start.astype(np.float32),
        gt_end=gt_end.astype(np.float32),
        gt_soft=gt_soft.astype(np.float32),
    )


class VideoLabels:
    """Transitions of one video, prepared so that the labels of any window are cheap to build."""

    def __init__(
        self,
        frame_num: int,
        ast_list: Sequence[Sequence[int]],
        gst_list: Sequence[Sequence[int]],
        boundary_half_width: int = 2,
        soft_edge_k: float = 2.0,
    ) -> None:
        self.frame_num = int(frame_num)
        self.boundary_half_width = int(boundary_half_width)
        self.soft_edge_k = float(soft_edge_k)
        ast_pairs, gst_pairs = normalize_transitions(self.frame_num, ast_list, gst_list)
        # Keep the annotation order (it does not affect the result: every operation is a
        # maximum or an assignment of 1.0), but index by start and end for the range query.
        self._ast = ast_pairs
        self._gst = gst_pairs
        self._ast_by_end = sorted(range(len(ast_pairs)), key=lambda i: ast_pairs[i][1])
        self._ast_ends = [ast_pairs[i][1] for i in self._ast_by_end]
        self._gst_by_end = sorted(range(len(gst_pairs)), key=lambda i: gst_pairs[i][1])
        self._gst_ends = [gst_pairs[i][1] for i in self._gst_by_end]

    def _near(self, pairs, by_end, ends, lo: int, hi: int) -> List[Tuple[int, int]]:
        """Pairs with ``e >= lo`` and ``s <= hi``, in annotation order."""
        first = bisect_left(ends, lo)
        idx = [i for i in by_end[first:] if pairs[i][0] <= hi]
        idx.sort()
        return [pairs[i] for i in idx]

    def clip(self, clip_start: int, clip_end: int) -> Dict[str, np.ndarray]:
        h = self.boundary_half_width
        ast = self._near(self._ast, self._ast_by_end, self._ast_ends, clip_start - h - 1, clip_end + h + 1)
        gst = self._near(self._gst, self._gst_by_end, self._gst_ends, clip_start - SOFT_REACH, clip_end + SOFT_REACH)
        return build_clip_labels(
            self.frame_num, ast, gst, clip_start, clip_end,
            boundary_half_width=h, soft_edge_k=self.soft_edge_k,
        )


def load_annotations(path: str) -> List[Tuple[str, int, list, list]]:
    """Annotation file as a list of ``(video key, frame_num, ast, gst)`` in file order."""
    with open(path, "r") as f:
        ann = json.load(f)
    out = []
    for vid, meta in ann.items():
        out.append((vid, int(meta["frame_num"]), meta.get("ast", []), meta.get("gst", [])))
    return out


def enumerate_windows(
    videos: Sequence[Tuple[str, int, list, list]],
    clip_len: int = 64,
    clip_stride: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """All windows in the order of the research data list.

    Returns ``(video_index, clip_start)``: two int64 arrays with one entry per window.
    """
    vidx: List[int] = []
    starts: List[int] = []
    for i, (_, frame_num, _, _) in enumerate(videos):
        if frame_num < clip_len:
            continue
        n = (frame_num - clip_len) // clip_stride + 1
        vidx.extend([i] * n)
        starts.extend(range(0, n * clip_stride, clip_stride))
    return np.asarray(vidx, dtype=np.int64), np.asarray(starts, dtype=np.int64)


def last_scored_frame_count(frame_num: int, clip_len: int = 64, clip_stride: int = 16) -> int:
    """Number of frames covered by complete windows: the end of the last window plus one.

    Validation in the research code scores a video only up to this frame (0 for a video
    shorter than one window).
    """
    if frame_num < clip_len:
        return 0
    return ((frame_num - clip_len) // clip_stride) * clip_stride + clip_len
