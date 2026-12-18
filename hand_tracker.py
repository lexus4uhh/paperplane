"""MediaPipe Hands tracking with palm-size normalisation and EMA smoothing.

The tracker wraps the legacy ``mediapipe.solutions.hands.Hands`` API, which is
present in the installed mediapipe 0.10.21 package and needs no external model
file.  Every detected hand is normalised so that no later logic depends on the
camera distance:

    palm       = dist(p0, p12)               # hand scale in pixels
    pinch      = dist(p4, p8) / palm         # dimensionless grip closure
    norm point = (p - p0) / palm             # for every control point

Normalised landmarks are smoothed with an exponential moving average
(``EMA_POS_ALPHA``) before they are handed to the controller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

import config as cfg

# Standard MediaPipe Hands skeleton connections (pairs of landmark indices).
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass
class Hand:
    """One detected hand in palm-normalised coordinates.

    Attributes:
        points: float array (21, 2) of ``(p - p0) / palm`` in image orientation
            (x to the right, y down), wrist at the origin.
        palm_px: palm size in pixels (dist(p0, p12)) after EMA smoothing.
        wrist_px: wrist position in frame pixels after EMA smoothing.
    """

    points: np.ndarray
    palm_px: float
    wrist_px: Tuple[float, float]

    @property
    def raw_px(self) -> np.ndarray:
        """Landmarks reconstructed in frame pixels for drawing."""
        origin = np.asarray(self.wrist_px, dtype=float)
        return origin + self.points * self.palm_px

    @property
    def pinch(self) -> float:
        """Dimensionless grip closure dist(p4, p8) / palm."""
        delta = self.points[cfg.THUMB_TIP_IDX] - self.points[cfg.INDEX_TIP_IDX]
        return float(np.linalg.norm(delta))

    @property
    def index_tip(self) -> np.ndarray:
        """Normalised index-tip position p8 (the velocity sample point)."""
        return self.points[cfg.INDEX_TIP_IDX]

    @classmethod
    def from_normalized(cls, points: np.ndarray, palm_px: float = 100.0,
                        wrist_px: Tuple[float, float] = (0.0, 0.0)) -> "Hand":
        """Build a hand from already-normalised points (used by the self-test)."""
        return cls(points=np.asarray(points, dtype=float).reshape(21, 2),
                   palm_px=float(palm_px),
                   wrist_px=(float(wrist_px[0]), float(wrist_px[1])))


class HandTracker:
    """Wraps MediaPipe Hands and returns smoothed, palm-normalised hands."""

    def __init__(self) -> None:
        self._hands = None
        self._ema_norm: Optional[np.ndarray] = None
        self._ema_palm = 0.0
        self._ema_wrist = np.zeros(2, dtype=float)
        self._init_mediapipe()

    def _init_mediapipe(self) -> None:
        """Create the legacy MediaPipe Hands solution or raise a clear error."""
        try:
            import mediapipe as mp
        except ImportError as exc:  # pragma: no cover - environment problem
            raise RuntimeError(
                "mediapipe is not installed; activate the project virtualenv") from exc
        if not (hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")):
            raise RuntimeError(
                "MediaPipe legacy solutions.hands API is not available in this "
                "mediapipe build; a local hand_landmarker.task would be required")
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=cfg.MAX_NUM_HANDS,
            min_detection_confidence=cfg.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=cfg.MIN_TRACKING_CONFIDENCE,
        )

    def _reset_smoothing(self) -> None:
        """Forget the EMA state so a re-appearing hand starts fresh."""
        self._ema_norm = None
        self._ema_palm = 0.0
        self._ema_wrist = np.zeros(2, dtype=float)

    def track(self, frame_bgr: np.ndarray) -> Optional[Hand]:
        """Detect one hand in a BGR frame and return it, or None if absent.

        Applies palm normalisation, rejects tiny hands (``MIN_PALM_PX``) and
        smooths normalised points, palm size and wrist position with EMA.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._hands.process(rgb)
        if not result.multi_hand_landmarks:
            self._reset_smoothing()
            return None

        height, width = frame_bgr.shape[:2]
        landmarks = result.multi_hand_landmarks[0].landmark
        pts = np.array([[lm.x * width, lm.y * height] for lm in landmarks], dtype=float)
        wrist = pts[cfg.WRIST_IDX]
        palm = float(np.linalg.norm(pts[cfg.PALM_END_IDX] - wrist))
        if palm < cfg.MIN_PALM_PX:
            self._reset_smoothing()
            return None
        norm = (pts - wrist) / palm

        if self._ema_norm is None:
            self._ema_norm = norm
            self._ema_palm = palm
            self._ema_wrist = wrist.copy()
        else:
            alpha = cfg.EMA_POS_ALPHA
            self._ema_norm = alpha * norm + (1.0 - alpha) * self._ema_norm
            self._ema_palm = alpha * palm + (1.0 - alpha) * self._ema_palm
            self._ema_wrist = alpha * wrist + (1.0 - alpha) * self._ema_wrist

        return Hand(points=self._ema_norm.copy(),
                    palm_px=float(self._ema_palm),
                    wrist_px=(float(self._ema_wrist[0]), float(self._ema_wrist[1])))

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._hands is not None:
            self._hands.close()
            self._hands = None
            self._reset_smoothing()
