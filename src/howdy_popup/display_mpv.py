"""Live preview via ffmpeg MJPEG → mpv (low-latency; matroska was chunk-buffering)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from howdy_popup.paths import PANEL_H, PANEL_W, WINDOW_H, WINDOW_W, runtime_dir


class MpvDisplay:
    """
    Write BGR frames into a floating mpv window.

    Uses MJPEG multipart — starts the window only when video arrives (no black flash),
    and doesn't batch like matroska did (no freeze-then-catch-up).
    """

    def __init__(
        self,
        width: int = PANEL_W,
        height: int = PANEL_H,
        win_w: int = WINDOW_W,
        win_h: int = WINDOW_H,
    ) -> None:
        self.width = width
        self.height = height
        self.win_w = win_w
        self.win_h = win_h
        self._ffmpeg: subprocess.Popen[bytes] | None = None
        self._mpv: subprocess.Popen[bytes] | None = None
        self._started = False
        self._logged_dead = False
        self._err = open(runtime_dir() / "howdy-mpv.log", "ab", buffering=0)

    @property
    def alive(self) -> bool:
        if self._ffmpeg is None or self._mpv is None:
            return False
        return self._ffmpeg.poll() is None and self._mpv.poll() is None

    def _start(self) -> bool:
        if self._started and self.alive:
            return True
        if not Path("/usr/bin/ffmpeg").exists() or not Path("/usr/bin/mpv").exists():
            return False
        try:
            # MJPEG multipart: each frame is a complete JPEG — zero GOP/container buffering
            self._ffmpeg = subprocess.Popen(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-fflags",
                    "nobuffer",
                    "-flags",
                    "low_delay",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "bgr24",
                    "-video_size",
                    f"{self.width}x{self.height}",
                    "-framerate",
                    "15",
                    "-i",
                    "-",
                    "-c:v",
                    "mjpeg",
                    "-q:v",
                    "6",
                    "-flush_packets",
                    "1",
                    "-f",
                    "mpjpeg",
                    "-",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._err,
            )
            # force-window=yes -> maps window immediately upon first decoded frame (no black box)
            # Explicit mpjpeg format + tiny probesize eliminates demuxer startup lag
            self._mpv = subprocess.Popen(
                [
                    "mpv",
                    "--no-config",
                    "--really-quiet",
                    "--no-audio",
                    "--no-input-default-bindings",
                    "--input-vo-keyboard=no",
                    "--osc=no",
                    "--border=no",
                    "--ontop",
                    "--force-window=yes",
                    f"--geometry={self.win_w}x{self.win_h}",
                    "--title=howdy-preview",
                    "--wayland-app-id=howdy.popup.preview",
                    "--x11-name=howdy.popup.preview",
                    "--demuxer=lavf",
                    "--demuxer-lavf-format=mpjpeg",
                    "--demuxer-lavf-o=fflags=+nobuffer",
                    "--demuxer-lavf-probesize=32",
                    "--demuxer-lavf-analyzeduration=0",
                    "--cache=no",
                    "--untimed",
                    "--no-correct-pts",
                    "--framedrop=vo",
                    "--video-latency-hacks=yes",
                    "--vd-lavc-threads=1",
                    "--profile=low-latency",
                    # polkit-agent-helper uses DevicePolicy=closed and only allows
                    # the camera and uinput. The gpu/VAAPI output opens
                    # /dev/dri/renderD128, gets EPERM, and mpv exits after one
                    # frame. sudo is not in that sandbox, so it stayed up.
                    # wlshm is software Wayland and does not touch the GPU node.
                    "--hwdec=no",
                    "--vo=wlshm",
                    "-",
                ],
                stdin=self._ffmpeg.stdout,
                stdout=subprocess.DEVNULL,
                stderr=self._err,
            )
            if self._ffmpeg.stdout is not None:
                self._ffmpeg.stdout.close()
            self._started = True
            return True
        except OSError:
            self.close()
            return False

    def prewarm(self) -> bool:
        """Start ffmpeg+mpv before first frame arrives so window maps instantaneously."""
        return self._start()

    def show_bgr(self, frame: np.ndarray) -> None:
        if frame is None:
            return
        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            import cv2

            frame = cv2.resize(frame, (self.width, self.height))
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)

        if not self._started:
            if not self._start():
                return

        if not self.alive or self._ffmpeg is None or self._ffmpeg.stdin is None:
            self._note_dead("show")
            return
        try:
            self._ffmpeg.stdin.write(frame.tobytes())
            self._ffmpeg.stdin.flush()
        except BrokenPipeError:
            self._note_dead("pipe")
            self.close()

    def _note_dead(self, why: str) -> None:
        if self._logged_dead:
            return
        self._logged_dead = True
        ff = self._ffmpeg.poll() if self._ffmpeg is not None else None
        mv = self._mpv.poll() if self._mpv is not None else None
        try:
            self._err.write(f"\n[display] dead why={why} ffmpeg={ff} mpv={mv}\n".encode())
        except OSError:
            pass

    def close(self) -> None:
        if self._ffmpeg is not None and self._ffmpeg.stdin:
            try:
                self._ffmpeg.stdin.close()
            except OSError:
                pass
        for proc in (self._ffmpeg, self._mpv):
            if proc is None:
                continue
            proc.terminate()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._ffmpeg = None
        self._mpv = None
        self._started = False
        if self._err is not None:
            try:
                self._err.close()
            except OSError:
                pass
            self._err = None
