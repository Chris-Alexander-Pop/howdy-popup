"""Relay real IR frames into a v4l2loopback device for Howdy."""

from __future__ import annotations

import fcntl
import struct
import subprocess
from pathlib import Path

import numpy as np

_VIDIOC_QUERYCAP = 0x80685600
_V4L2_CAP_VIDEO_CAPTURE = 0x00000001


class IrLoopbackRelay:
    """Owns ffmpeg stdin → LOOPBACK so Howdy can read without locking the real IR."""

    def __init__(self, loopback: str, width: int, height: int, fps: int = 15) -> None:
        self.loopback = loopback
        self.width = width
        self.height = height
        self.fps = fps
        self._ff: subprocess.Popen[bytes] | None = None

    @property
    def available(self) -> bool:
        return Path(self.loopback).exists()

    def capture_ready(self) -> bool:
        """True once v4l2loopback advertises V4L2_CAP_VIDEO_CAPTURE (safe for Howdy to open)."""
        try:
            with open(self.loopback, "rb", buffering=0) as f:
                buf = bytearray(104)
                fcntl.ioctl(f, _VIDIOC_QUERYCAP, buf)
                _caps, dev_caps = struct.unpack_from("<II", buf, 84)
                return bool(dev_caps & _V4L2_CAP_VIDEO_CAPTURE)
        except OSError:
            return False

    def start(self) -> bool:
        if not self.available:
            return False
        try:
            self._ff = subprocess.Popen(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-fflags",
                    "nobuffer",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "gray",
                    "-s",
                    f"{self.width}x{self.height}",
                    "-r",
                    str(self.fps),
                    "-i",
                    "-",
                    "-flush_packets",
                    "1",
                    "-f",
                    "v4l2",
                    "-pix_fmt",
                    "yuyv422",
                    self.loopback,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            self._ff = None
            return False
        return self._ff.stdin is not None

    def write_gray(self, gray: np.ndarray) -> bool:
        """Write one HxW uint8 grayscale frame. Returns False if relay died."""
        if self._ff is None or self._ff.stdin is None:
            return False
        if self._ff.poll() is not None:
            return False
        if gray.ndim != 2 or gray.shape != (self.height, self.width):
            return False
        try:
            self._ff.stdin.write(gray.tobytes())
            self._ff.stdin.flush()
            return True
        except BrokenPipeError:
            return False

    def close(self) -> None:
        if self._ff is None:
            return
        if self._ff.stdin:
            try:
                self._ff.stdin.close()
            except OSError:
                pass
        self._ff.terminate()
        try:
            self._ff.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self._ff.kill()
        self._ff = None
