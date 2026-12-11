"""Runtime paths and device defaults for Howdy framing preview."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = PACKAGE_ROOT / "assets"
IDLE_PNG = ASSETS_DIR / "preview-idle.png"

YUNET_MODEL = Path(
    os.environ.get(
        "HOWDY_YUNET_MODEL",
        "/usr/share/howdy/models/face_detection_yunet_2026may.onnx",
    )
)

# Real ASUS hardware nodes
RGB_DEVICE = os.environ.get(
    "HOWDY_PREVIEW_RGB",
    "/dev/v4l/by-path/pci-0000:c4:00.4-usb-0:1:1.0-video-index0",
)
IR_DEVICE = os.environ.get(
    "HOWDY_PREVIEW_IR",
    "/dev/v4l/by-path/pci-0000:c4:00.4-usb-0:1:1.2-video-index0",
)

# v4l2loopback relay — Howdy should open THIS, not the real IR node
LOOPBACK_DEVICE = os.environ.get("HOWDY_LOOPBACK", "/dev/video8")

PANEL_W = int(os.environ.get("HOWDY_PREVIEW_W", "640"))
PANEL_H = int(os.environ.get("HOWDY_PREVIEW_H", "400"))
DEFAULT_SECS = int(os.environ.get("HOWDY_PREVIEW_SECS", "14"))
# howdy add/test need the loopback after PAM auth; keep relay up longer
CLI_HOLD_SECS = int(os.environ.get("HOWDY_PREVIEW_CLI_SECS", "90"))

WINDOW_W = int(os.environ.get("HOWDY_PREVIEW_WIN_W", "320"))
WINDOW_H = int(os.environ.get("HOWDY_PREVIEW_WIN_H", "200"))


def runtime_dir() -> Path:
    uid = os.getuid()
    return Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{uid}"))


def until_path() -> Path:
    return runtime_dir() / "howdy-preview.until"


def pid_path() -> Path:
    return runtime_dir() / "howdy-preview.pid"


def frame_path() -> Path:
    return runtime_dir() / "howdy-preview.png"


def frame_path_alt(n: int) -> Path:
    """Alternating paths so hyprlock reloads content (same path gets cached)."""
    return runtime_dir() / f"howdy-preview-{'a' if n % 2 == 0 else 'b'}.png"


def ready_path() -> Path:
    return runtime_dir() / "howdy-preview.ready"


def hold_path() -> Path:
    """Present while a Howdy CLI that needs the camera (add/test) is in flight."""
    return runtime_dir() / "howdy-preview.hold"
