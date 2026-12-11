"""Compose live camera panel — raw IR (what Howdy sees) + face landmarks."""

from __future__ import annotations

import cv2
import numpy as np

from howdy_popup.detect import FaceHit


def _resize(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def compose_frame(
    rgb_bgr: np.ndarray | None,
    ir_gray: np.ndarray | None,
    faces: list[FaceHit],
    width: int,
    height: int,
    *,
    ir_live: bool,
) -> np.ndarray:
    """
    Prefer the raw IR feed (exact stream relayed to Howdy). Fall back to RGB.
    Tiny RGB PiP in the corner when RGB is available (skipped if another app holds RGB).
    """
    if ir_gray is not None:
        ir = _resize(
            ir_gray if ir_gray.ndim == 2 else cv2.cvtColor(ir_gray, cv2.COLOR_BGR2GRAY),
            width,
            height,
        )
        # Raw IR as BGR — this is what howdy-compare sees via the loopback
        panel = cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)
        badge = "IR RAW" if ir_live else "IR HOLD"
        badge_color = (0, 255, 180) if ir_live else (80, 180, 255)
    elif rgb_bgr is not None:
        panel = _resize(rgb_bgr, width, height)
        badge = "RGB ONLY"
        badge_color = (0, 140, 255)
    else:
        panel = np.zeros((height, width, 3), dtype=np.uint8)
        badge = "NO CAM"
        badge_color = (0, 80, 255)

    # Small live RGB inset (top-right) for framing reference when RGB camera is free
    if rgb_bgr is not None:
        inset_w, inset_h = width // 4, height // 4
        rgb_small = _resize(rgb_bgr, inset_w, inset_h)
        x0, y0 = width - inset_w - 8, 8
        panel[y0 : y0 + inset_h, x0 : x0 + inset_w] = rgb_small
        cv2.rectangle(panel, (x0 - 1, y0 - 1), (x0 + inset_w, y0 + inset_h), (180, 180, 180), 1)

    overlay = panel.copy()
    for face in faces:
        x, y, bw, bh = face.box
        color = (0, 230, 0) if face.score >= 0.8 else (0, 0, 230)
        cv2.rectangle(overlay, (x, y), (x + bw, y + bh), color, 2)
        cv2.putText(
            overlay,
            f"{face.score:.2f}",
            (x, min(height - 4, y + bh + 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )
        for px, py in face.landmarks:
            cv2.circle(overlay, (px, py), 3, (0, 255, 255), -1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.75, panel, 0.25, 0, panel)

    cv2.putText(
        panel,
        badge,
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        badge_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "LIVE" if faces else "SEEK",
        (width - 48, height - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 255, 0) if faces else (0, 200, 255),
        1,
        cv2.LINE_AA,
    )
    return panel
