"""Grip -> wind-up -> release state machine driven by normalised landmarks.

States (``ControlState``):

    IDLE     no plane held (no hand yet, or grip not achieved)
    HOLD     plane held in the pinched hand; back/down travel is tracked
    WINDUP   hand pulled back/down enough; a release may happen
    COOLDOWN gesture input is ignored after a release (``THROW_COOLDOWN``)

Rules implemented (see config.py for every threshold):

1. GRIP    : pinch < PINCH_CLOSED for GRIP_FRAMES consecutive frames => HOLD.
2. WINDUP  : in HOLD, net back/down travel >= WINDUP_MIN_BACK palm units => WINDUP.
3. RELEASE : in WINDUP, pinch > PINCH_OPEN, velocity forward/up and
             |v| >= RELEASE_MIN_SPEED => one ReleaseEvent.
4. Too slow: opening the pinch below the release speed cancels the wind-up,
             shows "TOO SLOW" and stays in HOLD.
5. Timeout : hand lost longer than WINDUP_TIMEOUT during WINDUP cancels the
             wind-up and returns to IDLE.
6. Cooldown: after a release, gesture input is ignored for THROW_COOLDOWN.
7. No hand : outside WINDUP the controller simply reports ``hand_present`` as
             False (the game shows the NO HAND paused state and keeps score).

Release velocity is the average index-tip (p8) velocity over the last
``VELOCITY_WINDOW`` seconds of samples, never a single-frame delta.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum

import config as cfg
from hand_tracker import Hand


class ControlState(Enum):
    """Controller states."""

    IDLE = "IDLE"
    HOLD = "HOLD"
    WINDUP = "WINDUP"
    COOLDOWN = "COOLDOWN"


@dataclass
class ReleaseEvent:
    """One release emitted by the controller (power and angle already clamped)."""

    power: float          # 0..1, mapped to launch speed v0 by the physics
    aim_angle_deg: float  # degrees above horizontal, in [MIN_ANGLE_DEG, MAX_ANGLE_DEG]
    speed: float          # palm units per second at release
    hand_x: float         # normalised index-tip position at release
    hand_y: float


def speed_to_power(speed: float) -> float:
    """Map hand speed (palm units/s) to release power in [0, 1]."""
    span = cfg.RELEASE_MAX_SPEED - cfg.RELEASE_MIN_SPEED
    return max(0.0, min(1.0, (speed - cfg.RELEASE_MIN_SPEED) / span))


def velocity_to_angle(vx: float, vy: float) -> float:
    """Map velocity (normalised coords, y down) to a clamped aim angle in degrees."""
    angle = math.degrees(math.atan2(-vy, vx))
    return max(cfg.MIN_ANGLE_DEG, min(cfg.MAX_ANGLE_DEG, angle))


def points_forward_up(vx: float, vy: float) -> bool:
    """True when velocity points forward (+x) and up (-y in image coordinates)."""
    return vx > 0.0 and vy < 0.0


class ThrowController:
    """State machine turning normalised hand frames into release events."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Return to the initial IDLE state and clear all tracking data."""
        self.state = ControlState.IDLE
        self.hand_present = False
        self.pinch = 1.0                     # last measured pinch (palm units)
        self.pinch_closed_frames = 0         # consecutive frames with pinch < PINCH_CLOSED
        self.open_threshold = cfg.PINCH_OPEN
        self.closed_samples = deque(maxlen=cfg.GRIP_FRAMES)
        self.grip_origin = (0.0, 0.0)
        self.grip_scale = 1.0
        self.samples: deque[tuple[float, float, float]] = deque()  # (t, tip_x, tip_y)
        self.velocity: tuple[float, float] = (0.0, 0.0)            # palm units / s
        self.velocity_speed = 0.0
        self.hold_anchor: tuple[float, float] = (0.0, 0.0)         # grip anchor (normalised)
        self.windup_progress = 0.0           # furthest back/down travel from the anchor
        self.windup_lost_since: float | None = None
        self.cooldown_start = 0.0
        self.preview_power = 0.0
        self.preview_angle_deg = cfg.DEFAULT_AIM_ANGLE_DEG
        self.last_release: ReleaseEvent | None = None
        self.message: str | None = None
        self.message_until = -1.0
        self._now = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def update(self, hand: Hand | None, now: float) -> ReleaseEvent | None:
        """Advance the state machine by one frame.

        ``hand`` is the smoothed normalised hand or None when no hand was
        detected; ``now`` is a monotonic clock in seconds.  Returns a
        ReleaseEvent exactly once per throw (when a release fires).
        """
        self._now = now
        if hand is None:
            self._on_no_hand(now)
            return None

        self.hand_present = True
        self.windup_lost_since = None
        if self.state == ControlState.COOLDOWN:
            self._update_cooldown(now)
            return None

        self.pinch = hand.pinch
        tip = hand.index_tip
        # Freeze the reference at grip. Subtracting the current wrist every
        # frame would remove the entire swing of a rigid hand.
        if self.state == ControlState.IDLE:
            self.grip_origin = hand.wrist_px
            self.grip_scale = hand.palm_px
            self.samples.clear()
        tip_x = (hand.wrist_px[0] - self.grip_origin[0] + float(tip[0]) * hand.palm_px) / self.grip_scale
        tip_y = (hand.wrist_px[1] - self.grip_origin[1] + float(tip[1]) * hand.palm_px) / self.grip_scale
        self._push_sample(now, tip_x, tip_y)
        self._update_velocity(now)

        closed = self.pinch < cfg.PINCH_CLOSED
        if closed:
            self.closed_samples.append(self.pinch)
        else:
            self.closed_samples.clear()
        self.pinch_closed_frames = self.pinch_closed_frames + 1 if closed else 0

        if self.state == ControlState.IDLE:
            self._update_idle(tip_x, tip_y)
            return None
        if self.state == ControlState.HOLD:
            self._update_hold(tip_x, tip_y)
            return None
        if self.state == ControlState.WINDUP:
            return self._update_windup(now, tip_x, tip_y)
        return None

    def active_message(self, now: float) -> str | None:
        """Return the transient message (e.g. TOO SLOW) if it is still visible."""
        if self.message is not None and now <= self.message_until:
            return self.message
        return None

    # ------------------------------------------------------------------
    # Hand lost
    # ------------------------------------------------------------------
    def _on_no_hand(self, now: float) -> None:
        """Handle a frame without a hand (rules 5 and 7)."""
        self.hand_present = False
        self.pinch_closed_frames = 0
        self.velocity = (0.0, 0.0)
        self.velocity_speed = 0.0
        self.samples.clear()

        if self.state == ControlState.WINDUP:
            if self.windup_lost_since is None:
                self.windup_lost_since = now
            elif now - self.windup_lost_since > cfg.WINDUP_TIMEOUT:
                self._abort_windup_to_idle(now)
        elif self.state == ControlState.HOLD:
            # No hand means the plane is no longer held; resume with a new grip.
            self.state = ControlState.IDLE
            self.windup_progress = 0.0
            self.preview_power = 0.0
        elif self.state == ControlState.COOLDOWN:
            self._update_cooldown(now)

    # ------------------------------------------------------------------
    # State handlers
    # ------------------------------------------------------------------
    def _update_idle(self, tip_x: float, tip_y: float) -> None:
        """IDLE -> HOLD after GRIP_FRAMES consecutive closed-pinch frames."""
        if self.pinch_closed_frames >= cfg.GRIP_FRAMES:
            # Leave a gap between a relaxed grip and a deliberate release.
            grip = sorted(self.closed_samples)[len(self.closed_samples) // 2]
            self.open_threshold = max(cfg.PINCH_OPEN, grip + 0.28)
            self.state = ControlState.HOLD
            self.hold_anchor = (tip_x, tip_y)
            self.windup_progress = 0.0
            self.preview_power = 0.0
            self.preview_angle_deg = cfg.DEFAULT_AIM_ANGLE_DEG

    def _update_hold(self, tip_x: float, tip_y: float) -> None:
        """HOLD: track net back/down travel and enter WINDUP when large enough."""
        if self.pinch > self.open_threshold:
            # Fingers clearly open in HOLD: the plane is let go without a throw.
            self.state = ControlState.IDLE
            self.windup_progress = 0.0
            self.preview_power = 0.0
            self.pinch_closed_frames = 0
            return
        progress = self._back_down_progress(tip_x, tip_y)
        if progress < 0.0:
            # Moved forward/up: re-anchor so only net back/down travel counts.
            self.hold_anchor = (tip_x, tip_y)
            progress = 0.0
        self.windup_progress = max(self.windup_progress, progress)
        self._update_preview()
        if progress >= cfg.WINDUP_MIN_BACK:
            self.windup_progress = progress
            self.state = ControlState.WINDUP
            self.windup_lost_since = None

    def _update_windup(self, now: float, tip_x: float, tip_y: float) -> ReleaseEvent | None:
        """WINDUP: emit a release, cancel with TOO SLOW, or keep tracking."""
        progress = self._back_down_progress(tip_x, tip_y)
        self.windup_progress = max(self.windup_progress, progress)
        self._update_preview()

        if self.pinch <= self.open_threshold:
            return None
        vx, vy = self.velocity
        if len(self.samples) < 3 or self.velocity_speed > 3 * cfg.RELEASE_MAX_SPEED:
            self._cancel_windup(now, "Try a smoother swing", tip_x, tip_y)
            return None
        if points_forward_up(vx, vy) and self.velocity_speed >= cfg.RELEASE_MIN_SPEED:
            return self._make_release(now)
        t, x, y = self.samples[-2]
        recent = math.hypot(tip_x - x, tip_y - y) / max(now - t, 1e-9)
        if min(recent, self.velocity_speed) < cfg.RELEASE_MIN_SPEED:
            # Rule 4: fingers opened but the hand is too slow to launch.
            self._cancel_windup(now, cfg.UI_STRINGS["too_slow"], tip_x, tip_y)
        else:
            self._cancel_windup(now, "Swing right and up", tip_x, tip_y)
        return None

    def _update_cooldown(self, now: float) -> None:
        """COOLDOWN -> IDLE once THROW_COOLDOWN has elapsed."""
        if now - self.cooldown_start >= cfg.THROW_COOLDOWN:
            self.state = ControlState.IDLE
            self.pinch_closed_frames = 0
            self.windup_progress = 0.0
            self.preview_power = 0.0

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _back_down_progress(self, tip_x: float, tip_y: float) -> float:
        """Signed travel from the grip anchor along BACK_DOWN_DIR (palm units)."""
        dx = tip_x - self.hold_anchor[0]
        dy = tip_y - self.hold_anchor[1]
        return dx * cfg.BACK_DOWN_DIR[0] + dy * cfg.BACK_DOWN_DIR[1]

    def _push_sample(self, now: float, x: float, y: float) -> None:
        """Store one index-tip sample and drop samples older than the window."""
        self.samples.append((now, x, y))
        cutoff = now - cfg.VELOCITY_WINDOW - 1e-9
        while len(self.samples) > 3 and self.samples[0][0] < cutoff:
            self.samples.popleft()

    def _update_velocity(self, now: float) -> None:
        """Average velocity over the samples inside the last VELOCITY_WINDOW."""
        if len(self.samples) < 2:
            self.velocity = (0.0, 0.0)
            self.velocity_speed = 0.0
            return
        # Slope of a least-squares line uses the whole window, reducing
        # sensitivity to noise at the first or last sample.
        mean = sum(t for t, _, _ in self.samples) / len(self.samples)
        weights = [t - mean for t, _, _ in self.samples]
        denom = sum(w * w for w in weights)
        if denom < 1e-12:
            self.velocity = (0.0, 0.0)
            self.velocity_speed = 0.0
            return
        vx, vy = (sum(w * point[i] for w, point in zip(weights, self.samples)) / denom
                  for i in (1, 2))
        self.velocity = (vx, vy)
        self.velocity_speed = math.hypot(vx, vy)

    def _update_preview(self) -> None:
        """Estimate the angle/power the throw would have if released right now."""
        vx, vy = self.velocity
        if self.velocity_speed > 1e-6 and points_forward_up(vx, vy):
            self.preview_angle_deg = velocity_to_angle(vx, vy)
            self.preview_power = speed_to_power(self.velocity_speed)
        else:
            self.preview_angle_deg = cfg.DEFAULT_AIM_ANGLE_DEG
            span = max(1e-6, cfg.WINDUP_PREVIEW_FULL - cfg.WINDUP_MIN_BACK)
            self.preview_power = max(0.0, min(1.0, (self.windup_progress - cfg.WINDUP_MIN_BACK) / span))

    def _make_release(self, now: float) -> ReleaseEvent:
        """Create the single release event and enter COOLDOWN."""
        vx, vy = self.velocity
        event = ReleaseEvent(
            power=speed_to_power(self.velocity_speed),
            aim_angle_deg=velocity_to_angle(vx, vy),
            speed=self.velocity_speed,
            hand_x=self.samples[-1][1],
            hand_y=self.samples[-1][2],
        )
        self.last_release = event
        self.preview_power = event.power
        self.preview_angle_deg = event.aim_angle_deg
        self.state = ControlState.COOLDOWN
        self.cooldown_start = now
        self.windup_lost_since = None
        return event

    def _cancel_windup(self, now: float, message: str, tip_x: float, tip_y: float) -> None:
        """Cancel the wind-up, stay in HOLD and show a transient message (rule 4)."""
        self.state = ControlState.HOLD
        self.windup_lost_since = None
        self.windup_progress = 0.0
        self.hold_anchor = (tip_x, tip_y)
        self.preview_power = 0.0
        self._set_message(now, message)

    def _abort_windup_to_idle(self, now: float) -> None:
        """Cancel the wind-up and return to IDLE after a hand-loss timeout (rule 5)."""
        self.state = ControlState.IDLE
        self.windup_lost_since = None
        self.windup_progress = 0.0
        self.preview_power = 0.0
        self.pinch_closed_frames = 0
        self._set_message(now, cfg.UI_STRINGS["windup_cancelled"])

    def _set_message(self, now: float, text: str) -> None:
        """Show a transient message for MESSAGE_TIME seconds."""
        self.message = text
        self.message_until = now + cfg.MESSAGE_TIME
