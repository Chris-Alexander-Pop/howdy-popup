"""YuNet face detection (same ONNX Howdy uses)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from howdy_popup.paths import YUNET_MODEL


@dataclass(frozen=True)
class FaceHit:
    box: tuple[int, int, int, int]  # x, y, w, h
    landmarks: tuple[tuple[int, int], ...]  # 5 points
    score: float


class FaceDetector:
    def __init__(self, width: int, height: int, model_path: str | None = None) -> None:
        path = model_path or str(YUNET_MODEL)
        if not YUNET_MODEL.exists() and model_path is None:
            raise FileNotFoundError(f"YuNet model missing: {YUNET_MODEL}")
        self._det = cv2.FaceDetectorYN.create(
            path,
            "",
            (width, height),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=5000,
        )
        self._size = (width, height)

    def set_size(self, width: int, height: int) -> None:
        if (width, height) != self._size:
            self._det.setInputSize((width, height))
            self._size = (width, height)

    def detect(self, bgr_or_gray: np.ndarray) -> list[FaceHit]:
        if bgr_or_gray.ndim == 2:
            frame = cv2.cvtColor(bgr_or_gray, cv2.COLOR_GRAY2BGR)
        else:
            frame = bgr_or_gray
        h, w = frame.shape[:2]
        self.set_size(w, h)
        _, faces = self._det.detect(frame)
        if faces is None:
            return []
        hits: list[FaceHit] = []
        for row in faces:
            x, y, bw, bh = (int(row[0]), int(row[1]), int(row[2]), int(row[3]))
            # YuNet: right-eye, left-eye, nose, right-mouth, left-mouth
            landmarks = tuple(
                (int(row[i]), int(row[i + 1])) for i in range(4, 14, 2)
            )
            hits.append(FaceHit(box=(x, y, bw, bh), landmarks=landmarks, score=float(row[14])))
        return hits
