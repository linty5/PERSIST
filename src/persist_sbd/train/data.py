"""Training clips for PERSIST: windows, labels, frames and augmentation put together.

Author: Tingyu Lin, Computer Vision Lab, TU Wien.
"""

import os
from typing import Dict, Sequence

import numpy as np
import torch

from . import augment, frames, windows

LABEL_KEYS = ("gt_labels", "gt_start", "gt_end", "gt_soft")


class TrainClips(torch.utils.data.Dataset):
    """One item per training window, in the order of the research data list.

    Returns ``(clip uint8 [3, 64, 112, 112], labels float32 [4, 64], window index, repeated frames)``.
    The random choices of a clip depend only on (seed, epoch, window index); set ``epoch`` before
    creating a new DataLoader iterator (workers are recreated every epoch).
    """

    def __init__(self, ann_path: str, video_root: str, index_path: str, order: Sequence[int],
                 seed: int, clip_len: int = 64, clip_stride: int = 64) -> None:
        self.videos = windows.load_annotations(ann_path)
        self.vidx, self.starts = windows.enumerate_windows(self.videos, clip_len, clip_stride)
        self.video_root = video_root
        self.index = frames.FrameIndex.load(index_path)
        self.order = tuple(int(x) for x in order)
        assert sorted(self.order) == [0, 1, 2, 3], self.order
        self.seed = int(seed)
        self.clip_len = int(clip_len)
        self.epoch = 0
        self._labeler = (-1, None)
        missing = [k for k, n, _, _ in self.videos if n >= clip_len and k not in self.index.row]
        assert not missing, "videos missing from the frame index: %r" % (missing[:5],)

    def __len__(self) -> int:
        return len(self.vidx)

    def labels(self, i: int) -> Dict[str, np.ndarray]:
        vi = int(self.vidx[i])
        if self._labeler[0] != vi:
            _, frame_num, ast, gst = self.videos[vi]
            self._labeler = (vi, windows.VideoLabels(frame_num, ast, gst))
        s = int(self.starts[i])
        return self._labeler[1].clip(s, s + self.clip_len - 1)

    def read(self, i: int):
        key = self.videos[int(self.vidx[i])][0]
        start = int(self.starts[i])
        pts, keypos, pts_ok = self.index.video(key)
        path = os.path.join(self.video_root, key)
        try:
            return frames.read_window(path, pts, keypos, pts_ok, start, self.clip_len, threads=1)
        except frames.FrameMismatch:
            # Second attempt without seeking: decode from the beginning and match timestamps.
            return frames.read_window(path, pts, keypos[:0], pts_ok, start, self.clip_len, threads=1)

    def item(self, i: int, params: Dict[str, float]):
        """One clip with given random choices."""
        i = int(i)
        lab = self.labels(i)
        imgs, padded = self.read(i)
        clip = augment.train_clip(imgs, self.order, params)
        y = np.stack([lab[k] for k in LABEL_KEYS], axis=0)
        return torch.from_numpy(clip), torch.from_numpy(y), i, int(padded)

    def __getitem__(self, i: int):
        return self.item(i, augment.draw_params(self.seed, self.epoch, int(i)))


def worker_init(_: int) -> None:
    """Set one OpenCV and PyTorch thread per loading process."""
    import cv2
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
