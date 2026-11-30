"""Frame-accurate random access to video files with PyAV and memory mapping.

Author: Tingyu Lin, Computer Vision Lab, TU Wien.
"""

import mmap
import os
import zlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

AVSEEK_SIZE = 0x10000
IO_BUFFER = 1 << 20


class MappedFile:
    """Read-only file-like object over a memory map of a file."""

    def __init__(self, path: str) -> None:
        self._fd = os.open(path, os.O_RDONLY)
        try:
            self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        except Exception:
            os.close(self._fd)
            raise
        self.size = len(self._mm)

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            return self._mm.read()
        return self._mm.read(n)

    def seek(self, pos: int, whence: int = 0) -> int:
        if whence == AVSEEK_SIZE:
            return self.size
        self._mm.seek(pos, whence)
        return self._mm.tell()

    def tell(self) -> int:
        return self._mm.tell()

    def close(self) -> None:
        try:
            self._mm.close()
        finally:
            os.close(self._fd)


def _open(path: str, threads: int):
    import av
    f = MappedFile(path)
    try:
        # metadata_errors: a few ClipShots files carry title tags that are not UTF-8; PyAV's default ("strict")
        # refuses to open them (UnicodeDecodeError). The tags are not used, so undecodable bytes are dropped.
        container = av.open(f, mode="r", buffer_size=IO_BUFFER, metadata_errors="ignore")
    except Exception:
        f.close()
        raise
    stream = container.streams.video[0]
    if threads == 1:
        stream.thread_type = "NONE"
    else:
        stream.thread_type = "AUTO"
        if threads > 1:
            stream.codec_context.thread_count = threads
    return f, container, stream


def picture_crc(frame) -> int:
    """Checksum of the decoded picture in its native pixel format (RGB if PyAV cannot export that format)."""
    try:
        arr = frame.to_ndarray()
    except ValueError:
        arr = frame.to_ndarray(format="rgb24")
    return zlib.crc32(np.ascontiguousarray(arr)) & 0xFFFFFFFF


def build_index(path: str, threads: int = 0, with_crc: bool = True) -> Dict[str, object]:
    """Decode a video once from the beginning: timestamps, key-frame flags and picture checksums."""
    f, container, stream = _open(path, threads)
    pts: List[int] = []
    key: List[bool] = []
    crc: List[int] = []
    width = height = 0
    try:
        for frame in container.decode(stream):
            pts.append(-1 if frame.pts is None else int(frame.pts))
            key.append(bool(frame.key_frame))
            if with_crc:
                crc.append(picture_crc(frame))
            if not width:
                width, height = frame.width, frame.height
        info = {
            "n": len(pts),
            "pts": np.asarray(pts, dtype=np.int64),
            "key": np.asarray(key, dtype=bool),
            "crc": np.asarray(crc, dtype=np.uint32),
            "width": int(width), "height": int(height),
            "codec": stream.codec_context.name,
        }
    finally:
        container.close()
        f.close()
    p = info["pts"]
    info["pts_ok"] = bool(len(p) > 0 and (p >= 0).all() and (np.diff(p) > 0).all()) if len(p) else False
    return info


class FrameIndex:
    """Timestamps and key frames of many videos, stored as flat arrays."""

    def __init__(self, keys: Sequence[str], counts: np.ndarray, pts: np.ndarray, keypos: np.ndarray,
                 keypos_counts: np.ndarray, pts_ok: np.ndarray, crc: Optional[np.ndarray] = None) -> None:
        self.keys = list(keys)
        self.row = {k: i for i, k in enumerate(self.keys)}
        self.counts = np.asarray(counts, dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.counts)])
        self.pts = pts
        self.keypos = keypos
        self.keypos_offsets = np.concatenate([[0], np.cumsum(np.asarray(keypos_counts, dtype=np.int64))])
        self.pts_ok = np.asarray(pts_ok, dtype=bool)
        self.crc = crc

    @classmethod
    def from_infos(cls, keys: Sequence[str], infos: Sequence[Dict[str, object]]) -> "FrameIndex":
        counts = np.asarray([i["n"] for i in infos], dtype=np.int64)
        pts = np.concatenate([i["pts"] for i in infos]) if len(infos) else np.zeros(0, np.int64)
        kp = [np.flatnonzero(i["key"]).astype(np.int32) for i in infos]
        keypos = np.concatenate(kp) if kp else np.zeros(0, np.int32)
        crc = np.concatenate([i["crc"] for i in infos]) if len(infos) and len(infos[0]["crc"]) == infos[0]["n"] else None
        return cls(keys, counts, pts, keypos, [len(k) for k in kp], [i["pts_ok"] for i in infos], crc)

    def save(self, path: str) -> None:
        arrays = dict(keys=np.asarray(self.keys), counts=self.counts, pts=self.pts, keypos=self.keypos,
                      keypos_counts=np.diff(self.keypos_offsets), pts_ok=self.pts_ok)
        if self.crc is not None:
            arrays["crc"] = self.crc
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str, with_crc: bool = False) -> "FrameIndex":
        z = np.load(path, allow_pickle=False)
        crc = z["crc"] if with_crc and "crc" in z.files else None
        return cls([str(k) for k in z["keys"]], z["counts"], z["pts"], z["keypos"], z["keypos_counts"], z["pts_ok"], crc)

    def count(self, key: str) -> int:
        return int(self.counts[self.row[key]])

    def video(self, key: str) -> Tuple[np.ndarray, np.ndarray, bool]:
        r = self.row[key]
        return (self.pts[self.offsets[r]:self.offsets[r + 1]],
                self.keypos[self.keypos_offsets[r]:self.keypos_offsets[r + 1]], bool(self.pts_ok[r]))

    def video_crc(self, key: str) -> np.ndarray:
        r = self.row[key]
        return self.crc[self.offsets[r]:self.offsets[r + 1]]


class FrameMismatch(RuntimeError):
    pass


def read_window(path: str, pts: np.ndarray, keypos: np.ndarray, pts_ok: bool, start: int, length: int,
                threads: int = 1, want_crc: bool = False, pad_end: bool = True):
    """Frames ``start .. start+length-1`` of a video as H x W x 3 uint8 RGB arrays.

    ``pts`` and ``keypos`` come from the index of this video. If the video has fewer frames
    than requested and ``pad_end`` is set, the last available frame is repeated (the number of
    repeated frames is returned). With ``want_crc`` the picture checksums are returned instead
    of the RGB arrays, for verification against the index.
    """
    n_avail = len(pts)
    if start < 0 or start >= n_avail:
        raise FrameMismatch("frame %d outside the %d decoded frames of %s" % (start, n_avail, path))
    end = min(start + length, n_avail)
    f, container, stream = _open(path, threads)
    out = []
    try:
        if pts_ok:
            k = int(keypos[np.searchsorted(keypos, start, side="right") - 1]) if len(keypos) and keypos[0] <= start else 0
            if k > 0:
                container.seek(int(pts[k]), stream=stream, backward=True, any_frame=False)
            want = pts[start:end]
            for frame in container.decode(stream):
                p = frame.pts
                if p is None or p < want[0]:
                    continue
                if p != want[len(out)]:
                    raise FrameMismatch("%s: expected timestamp %d for frame %d, decoder returned %d"
                                        % (path, int(want[len(out)]), start + len(out), int(p)))
                out.append(picture_crc(frame) if want_crc else frame.to_ndarray(format="rgb24"))
                if len(out) == end - start:
                    break
        else:
            # Timestamps are unusable: decode from the beginning and count.
            for i, frame in enumerate(container.decode(stream)):
                if i < start:
                    continue
                out.append(picture_crc(frame) if want_crc else frame.to_ndarray(format="rgb24"))
                if len(out) == end - start:
                    break
    finally:
        container.close()
        f.close()
    if len(out) != end - start:
        raise FrameMismatch("%s: got %d of %d frames from frame %d" % (path, len(out), end - start, start))
    padded = start + length - end
    if padded:
        if not pad_end:
            raise FrameMismatch("%s: only %d frames, window %d..%d needs more" % (path, n_avail, start, start + length - 1))
        out.extend([out[-1]] * padded)
    return out, padded
