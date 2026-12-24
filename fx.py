"""Optional procedural decorative effects driven by sums of sines.

Everything here is vectorised with numpy and drawn with plain ``cv2`` calls:
wind streaks drifting across the sky, slowly moving cloud blobs and a pulsing
power-bar factor.  The module is purely cosmetic - the game logic never reads
from it - and can be disabled with ``--no-fx`` or the ``F`` key.

No bitmap images, no font generation and no whole-frame FFT: only sums of
sine waves evaluated on small numpy arrays.
"""

from __future__ import annotations

import cv2
import numpy as np

import config as cfg


def pulse(time_s: float) -> float:
    """Return a 0..1 pulse from a sum of two sines (power-bar glow)."""
    raw = (np.sin(cfg.FX_PULSE_OMEGA * time_s)
           + np.sin(cfg.FX_PULSE_OMEGA * cfg.FX_PULSE_HARMONIC * time_s + cfg.FX_PULSE_PHASE))
    value = 0.5 + cfg.FX_PULSE_MIX * float(raw)
    return max(0.0, min(1.0, value))


class Fx:
    """Holds particle state and draws sine-sum wind streaks and clouds."""

    def __init__(self, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.time = 0.0

        n = cfg.FX_STREAK_COUNT
        self._streak_x = rng.uniform(-cfg.FX_STREAK_MARGIN,
                                     cfg.FRAME_WIDTH + cfg.FX_STREAK_MARGIN, n)
        y_min = cfg.FX_STREAK_Y_MIN_FRAC * cfg.FRAME_HEIGHT
        y_max = cfg.FX_STREAK_Y_MAX_FRAC * cfg.FRAME_HEIGHT
        self._streak_y = rng.uniform(y_min, y_max, n)
        self._streak_phase = rng.uniform(0.0, 2.0 * np.pi, n)
        self._streak_len = rng.uniform(cfg.FX_STREAK_LENGTH_MIN,
                                       cfg.FX_STREAK_LENGTH_MAX, n)
        self._streak_speed = rng.uniform(0.7, 1.3, n)

        m = cfg.FX_CLOUD_COUNT
        self._cloud_x = rng.uniform(cfg.FX_CLOUD_MIN_RADIUS,
                                    cfg.FRAME_WIDTH - cfg.FX_CLOUD_MIN_RADIUS, m)
        cy_min = cfg.FX_CLOUD_Y_MIN_FRAC * cfg.FRAME_HEIGHT
        cy_max = cfg.FX_CLOUD_Y_MAX_FRAC * cfg.FRAME_HEIGHT
        self._cloud_y = rng.uniform(cy_min, cy_max, m)
        self._cloud_r = rng.uniform(cfg.FX_CLOUD_MIN_RADIUS,
                                    cfg.FX_CLOUD_MAX_RADIUS, m)
        self._cloud_phase = rng.uniform(0.0, 2.0 * np.pi, m)

    # ------------------------------------------------------------------
    def update(self, dt: float, wind_x: float) -> None:
        """Advance the particles by dt seconds under the given wind (px/s^2)."""
        self.time += dt
        speed = (cfg.FX_STREAK_BASE_SPEED + cfg.FX_STREAK_WIND_GAIN * wind_x)
        self._streak_x += speed * self._streak_speed * dt
        span = cfg.FRAME_WIDTH + 2.0 * cfg.FX_STREAK_MARGIN
        self._streak_x = np.mod(self._streak_x + cfg.FX_STREAK_MARGIN, span) - cfg.FX_STREAK_MARGIN

        cloud_speed = cfg.FX_CLOUD_SPEED + cfg.FX_CLOUD_WIND_GAIN * wind_x
        self._cloud_x += cloud_speed * dt
        self._cloud_x = np.mod(self._cloud_x + 80.0, cfg.FRAME_WIDTH + 160.0) - 80.0

    # ------------------------------------------------------------------
    def draw(self, frame: np.ndarray, wind_x: float) -> None:
        """Draw clouds and wind streaks onto the BGR frame in place."""
        self._draw_clouds(frame)
        self._draw_streaks(frame, wind_x)

    def _draw_clouds(self, frame: np.ndarray) -> None:
        """Draw lumpy procedural clouds as sets of overlapping circles."""
        wobble = cfg.FX_CLOUD_BOB * np.sin(cfg.FX_CLOUD_BOB_OMEGA * self.time + self._cloud_phase)
        ys = self._cloud_y + wobble
        for cx, cy, r in zip(self._cloud_x, ys, self._cloud_r):
            radius = int(r)
            cv2.circle(frame, (int(cx), int(cy)), radius, cfg.COLOR_FX_CLOUD, -1)
            cv2.circle(frame, (int(cx - r * 0.8), int(cy + r * 0.25)),
                       max(1, int(r * 0.7)), cfg.COLOR_FX_CLOUD, -1)
            cv2.circle(frame, (int(cx + r * 0.85), int(cy + r * 0.3)),
                       max(1, int(r * 0.65)), cfg.COLOR_FX_CLOUD, -1)

    def _draw_streaks(self, frame: np.ndarray, wind_x: float) -> None:
        """Draw wind streaks; the sine sum shapes their vertical wobble."""
        t = self.time
        wobble = cfg.FX_STREAK_WOBBLE * (
            np.sin(cfg.FX_STREAK_WOBBLE_OMEGA * t + self._streak_phase)
            + cfg.FX_STREAK_SECOND_HARMONIC
            * np.sin(cfg.FX_STREAK_WOBBLE_OMEGA2 * t
                     + self._streak_phase * cfg.FX_STREAK_PHASE_MUL)
        )
        ys = self._streak_y + wobble
        pressure = min(1.0, abs(wind_x) / max(1.0, cfg.WIND_RANGE_PX_S2))
        lengths = self._streak_len * (0.75 + 0.5 * pressure)
        x2s = self._streak_x + lengths
        for x1, x2, y in zip(self._streak_x, x2s, ys):
            cv2.line(frame, (int(x1), int(y)), (int(x2), int(y)),
                     cfg.COLOR_FX_STREAK, 1, cv2.LINE_AA)
