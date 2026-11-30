"""Verified GitHub downloads for the default model fallback.

Author: Tingyu Lin, Computer Vision Lab, TU Wien.
"""

import hashlib
import os
import tempfile
from http.client import HTTPException
from pathlib import Path
from typing import Dict, Tuple
from urllib.request import Request, urlopen


DEFAULT_RELEASE = "v1.2.0"
RELEASE_REPO = "linty5/PERSIST"
RELEASE_BASE_URL = f"https://github.com/{RELEASE_REPO}/releases/download/{DEFAULT_RELEASE}"
DOWNLOAD_FILES = {
    "config.json": {
        "bytes": 3590,
        "sha256": "09c01cc293a2c0e9a6dda3e471b7bc532e3cef2283e9c23a657038a83497ff41",
    },
    "model.safetensors": {
        "bytes": 52829488,
        "sha256": "cf4eb5c9ffe3f7e15d7fa6e88272fd65ab6f7d6edeb655549ce2140cd48bf170",
    },
    "seed1/config.json": {
        "bytes": 3588,
        "sha256": "21b74db566dc567b498644a9620a49aa81b2f2f1dee28083455869aed17cb144",
    },
    "seed1/model.safetensors": {
        "bytes": 52829488,
        "sha256": "a8e94ad611d9a47c1a17c0f19472086c8027ac6afbfca7e1ea12c2c730e1aa58",
    },
    "seed21/config.json": {
        "bytes": 3590,
        "sha256": "b5c9a5ac9a77451a8c91d0183831bb50adc0101ce84dbd476e22e20696cce81e",
    },
    "seed21/model.safetensors": {
        "bytes": 52829488,
        "sha256": "789343326079f98cba2474425dc6c727acf3174c79d7b8789e08efc659e75704",
    },
}


def offline_mode(local_files_only: bool = False) -> bool:
    """Also honour HF_HUB_OFFLINE when it was set after the Hub client was imported."""
    value = os.environ.get("HF_HUB_OFFLINE", "").strip().lower()
    return bool(local_files_only or value not in ("", "0", "false", "no", "off"))


def _verified(path: Path, expected: Dict) -> bool:
    try:
        if path.stat().st_size != expected["bytes"]:
            return False
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest() == expected["sha256"]
    except OSError:
        return False


def _fetch(path: Path, expected: Dict, asset: str) -> None:
    """Publish only a verified complete download; preserve any valid concurrent result."""
    temporary = None
    try:
        fd, name = tempfile.mkstemp(prefix="." + path.name + "-", suffix=".part", dir=str(path.parent))
        temporary = Path(name)
        os.close(fd)
        request = Request(RELEASE_BASE_URL + "/" + asset.replace("/", "-"),
                          headers={"User-Agent": f"persist_sbd/{DEFAULT_RELEASE[1:]}"})
        digest, size = hashlib.sha256(), 0
        with urlopen(request, timeout=30) as response, temporary.open("wb") as stream:
            for block in iter(lambda: response.read(1 << 20), b""):
                size += len(block)
                if size > expected["bytes"]:
                    raise RuntimeError("GitHub model file exceeds its expected size: " + path.name)
                stream.write(block)
                digest.update(block)
        if size != expected["bytes"]:
            raise RuntimeError("GitHub model download is incomplete: " + path.name)
        if digest.hexdigest() != expected["sha256"]:
            raise RuntimeError("GitHub model SHA-256 verification failed: " + path.name)
        if not _verified(path, expected):
            os.replace(str(temporary), str(path))
    except (OSError, HTTPException) as exc:
        raise RuntimeError("could not download " + path.name + " from GitHub Release "
                           + DEFAULT_RELEASE + ": " + str(exc)) from exc
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass  # keep the original download error


def release_files(cache_dir: str, local_files_only: bool = False, variant: str = "") -> Tuple[str, str]:
    """Resolve verified config and weights in a cache separate from Hub snapshots."""
    cache = Path(cache_dir) / "persist_sbd" / "github" / DEFAULT_RELEASE
    sub = f"{variant}/" if variant else ""
    names = sub + "config.json", sub + "model.safetensors"
    missing = [name for name in names if not _verified(cache / name, DOWNLOAD_FILES[name])]
    if missing and offline_mode(local_files_only):
        raise RuntimeError("the official model is missing or corrupt in the local cache (" + ", ".join(missing)
                           + "); offline mode prevents a GitHub download. Run persist_sbd --download "
                           "once with network access, or pass a local folder with --model")
    if missing:
        try:
            (cache / sub).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError("cannot create the model cache: " + str(exc)) from exc
        for name in missing:
            path, expected = cache / name, DOWNLOAD_FILES[name]
            if not _verified(path, expected):  # another process may have completed this file
                _fetch(path, expected, name)
    config, weights = names
    return str(cache / config), str(cache / weights)
