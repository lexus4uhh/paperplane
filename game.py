"""Game flow for the three-throw paper plane challenge.

States (``GameState``)::

    INTRO  -> title, goal and hints; starts with SPACE or by gripping the plane
    PLAY   -> HOLD / WINDUP while the plane is in the hand; a release launches it
    FLY    -> the plane follows the physics until it lands or leaves the frame
    RESULT -> per-throw error, HIT/MISS and wind; grip again for the next throw
    FINAL  -> hits out of three, average error, best throw, per-throw wind

Every throw gets a fresh random wind (``WIND_RANGE_PX_S2``) that is shown on
the HUD.  Hand loss outside WINDUP never resets the game: the controller simply
reports no hand and the renderer shows the "NO HAND" paused hint.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum

import config as cfg
import physics
from control import ControlState, ReleaseEvent, ThrowController
from hand_tracker import Hand

# Target half-width and wind strength relative to the standard challenge.
LEVELS = {"Easy": (1.5, 0.5), "Normal": (1.0, 1.0), "Expert": (0.625, 1.25)}


class GameState(Enum):
    """Top-level game states."""

    INTRO = "INTRO"
    PLAY = "PLAY"
    FLY = "FLY"
    RESULT = "RESULT"
    FINAL = "FINAL"


@dataclass
class ThrowResult:
    """Recorded outcome of a single throw."""

    index: int            # 1-based throw number
    wind: float           # wind acceleration used for the throw (px/s^2)
    power: float          # release power 0..1
    angle_deg: float      # release angle in degrees above horizontal
    v0: float             # launch speed in px/s
    landing_x: float      # landing (or frame-exit) x in pixels
    outcome: str          # physics outcome tag: ground / out / timeout
    error_m: float        # |landing_x - zone centre| in metres
    points: int
    hit: bool             # True when the landing was inside the zone


class Game:
    """Owns the controller, the plane, the score and the state machine."""

    def __init__(self, rng: random.Random | None = None, *, demo: bool = False) -> None:
        self.demo = demo
        self.level = "Normal"
        self.practice = False
        self.record = 0
        self.save_failed = False
        self.camera_lost = False
        self.hint = ""
        self.tutorial = False
        self.rng = rng if rng is not None else random.Random()
        self.controller = ThrowController()
        self.clock = 0.0
        self.paused = False
        self.fx_enabled = True
        self.hand: Hand | None = None         # last observed hand, for drawing only
        self.hand_present = False             # whether a hand was seen this frame
        self.reset_to_intro()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def reset_to_intro(self) -> None:
        """Reset everything and show the INTRO screen."""
        self.save_failed = False
        self.tutorial = False
        self.paused = False
        self.state = GameState.INTRO
        self.throws: list[ThrowResult] = []
        self.current_wind = 0.0
        self.plane: physics.Plane | None = None
        self.last_throw: ThrowResult | None = None
        self.result_timer = 0.0
        self.release_pending: ReleaseEvent | None = None
        self.hand = None
        self.hand_present = False
        self.controller.reset()
        if self.demo:
            self.controller.preview_power = 0.25

    def begin(self) -> None:
        """Start the game from INTRO (SPACE) and roll the first wind."""
        if self.state != GameState.INTRO:
            return
        self._start_round()

    def restart(self) -> None:
        """Restart the whole game from any state (R key)."""
        self.reset_to_intro()
        self._start_round()

    def _start_round(self) -> None:
        """Enter PLAY and roll the wind for the upcoming throw."""
        self.state = GameState.PLAY
        self.plane = None
        self.result_timer = 0.0
        if self.practice:
            self.current_wind = 0.0
        elif self.demo:
            winds = (0, 1, -1)
            self.current_wind = winds[len(self.throws) % len(winds)] * cfg.WIND_RANGE_PX_S2
        else:
            self.current_wind = physics.make_wind(self.rng)
        self.current_wind *= LEVELS[self.level][1]

    @property
    def half_width(self):
        return physics.landing_zone_half_width() * LEVELS[self.level][0]

    @property
    def score(self):
        return sum(t.points for t in self.throws)

    @property
    def complete(self):
        return not self.practice and len(self.throws) >= cfg.THROWS_PER_GAME

    def demo_key(self, key: int) -> None:
        """Adjust the preview or launch through the same path as a gesture."""
        if not self.demo or self.paused:
            return
        if self.state == GameState.RESULT and key == 32:
            if not self.complete:
                self._start_round()
            else:
                self.skip_result()
        elif self.state == GameState.PLAY:
            ctrl = self.controller
            if key in (ord("a"), ord("d")):
                delta = 0.01 if key == ord("d") else -0.01
                ctrl.preview_power = round(min(1.0, max(0.0, ctrl.preview_power + delta)), 2)
            elif key in (ord("w"), ord("s")):
                angle = ctrl.preview_angle_deg + (1 if key == ord("w") else -1)
                ctrl.preview_angle_deg = min(cfg.MAX_ANGLE_DEG, max(cfg.MIN_ANGLE_DEG, angle))
            elif key == 32:
                self._launch(ReleaseEvent(ctrl.preview_power, ctrl.preview_angle_deg, 0, 0, 0))

    # ------------------------------------------------------------------
    # Main tick
    # ------------------------------------------------------------------
    def update(self, hand: Hand | None, dt: float) -> None:
        """Advance the game by dt seconds using the current hand observation."""
        if self.paused:
            return
        self.clock += dt
        self.hand = hand
        self.hand_present = hand is not None
        if self.state == GameState.INTRO:
            self._update_intro(hand)
        elif self.state == GameState.PLAY:
            self._update_play(hand)
        elif self.state == GameState.FLY:
            self._update_fly(hand, dt)
        elif self.state == GameState.RESULT:
            self._update_result(hand, dt)
        # FINAL waits for R; no per-frame simulation needed.

    def _update_intro(self, hand: Hand | None) -> None:
        """INTRO: a grip starts the game, otherwise wait for SPACE."""
        self.controller.update(hand, self.clock)
        if self.controller.state == ControlState.HOLD:
            self._start_round()

    def _update_play(self, hand: Hand | None) -> None:
        """PLAY: run the controller; a release event launches the plane."""
        if self.demo:
            return
        event = self.controller.update(hand, self.clock)
        if event is not None:
            self._launch(event)

    def _launch(self, event: ReleaseEvent) -> None:
        """Create the plane from a release event and enter FLY."""
        self.plane = physics.Plane.launched(event.power, event.aim_angle_deg, self.current_wind)
        self.release_pending = event
        self.state = GameState.FLY

    def _update_fly(self, hand: Hand | None, dt: float) -> None:
        """FLY: physics continues without hand input; land or exit ends it."""
        # The hand is deliberately not fed to the controller during the flight:
        # the flight must continue even if the hand is lost (rule 7).
        self.controller.update(None, self.clock)
        if self.plane is None:
            self.state = GameState.PLAY
            return
        outcome = self.plane.step(dt)
        if outcome != physics.OUTCOME_FLYING:
            self._finish_throw(outcome)

    def _finish_throw(self, outcome: str) -> None:
        """Record the throw result, then show RESULT (or FINAL after the third)."""
        plane = self.plane
        event = self.release_pending
        assert plane is not None
        wind = self.current_wind
        power = event.power if event is not None else 0.0
        angle = event.aim_angle_deg if event is not None else 0.0
        distance = abs(plane.x - physics.landing_zone_center())
        hit = outcome == physics.OUTCOME_GROUND and distance <= self.half_width
        points = round(100 - 50 * distance / self.half_width) if hit else 0
        result = ThrowResult(
            index=self.throw_number,
            wind=wind,
            power=power,
            angle_deg=angle,
            v0=physics.power_to_v0(power),
            landing_x=plane.x,
            outcome=outcome,
            error_m=physics.landing_error_m(plane.x),
            hit=hit, points=points,
        )
        if self.practice:
            self.throws.clear()
        self.throws.append(result)
        self.last_throw = result
        self.result_timer = 0.0
        self.state = GameState.RESULT

    def _update_result(self, hand: Hand | None, dt: float) -> None:
        """RESULT: wait for a re-grip (next throw), SPACE on the last, or the timer."""
        self.result_timer += dt
        last_round = self.complete
        if last_round:
            if self.result_timer >= cfg.RESULT_TO_FINAL_DELAY:
                self.state = GameState.FINAL
            return
        self.controller.update(hand, self.clock)
        if self.controller.state == ControlState.HOLD:
            self._start_round()

    def skip_result(self) -> None:
        """SPACE in RESULT: advance to FINAL on the last throw (or stay otherwise)."""
        if self.state == GameState.RESULT and self.complete:
            self.state = GameState.FINAL

    # ------------------------------------------------------------------
    # Derived values for rendering
    # ------------------------------------------------------------------
    @property
    def throw_number(self) -> int:
        """1-based number of the throw currently played, in flight or just shown."""
        if self.state == GameState.RESULT and self.throws:
            return self.throws[-1].index
        if self.practice and self.throws:
            return self.throws[-1].index + 1
        return min(len(self.throws) + 1, cfg.THROWS_PER_GAME)

    @property
    def hits(self) -> int:
        """Number of HIT throws so far."""
        return sum(1 for t in self.throws if t.hit)

    @property
    def average_error(self) -> float | None:
        """Mean landing error in metres over the throws recorded so far."""
        errors = [t.error_m for t in self.throws if t.outcome == physics.OUTCOME_GROUND]
        return sum(errors) / len(errors) if errors else None

    @property
    def best_throw(self) -> ThrowResult | None:
        """Throw with the smallest error (ties resolved to the earliest)."""
        landed = (t for t in self.throws if t.outcome == physics.OUTCOME_GROUND)
        return min(landed, key=lambda t: (t.error_m, t.index), default=None)

    @property
    def plane_in_hand(self) -> bool:
        """True while the player is holding the plane (HOLD or WINDUP)."""
        return (self.state == GameState.PLAY
                and (self.demo or self.controller.state in (ControlState.HOLD, ControlState.WINDUP)))

    @property
    def winding_up(self) -> bool:
        """True while the controller is in WINDUP (preview arc visible)."""
        return (self.state == GameState.PLAY
                and (self.demo or self.controller.state == ControlState.WINDUP))

    @property
    def needs_hand(self) -> bool:
        """True in states where the player is expected to show a hand."""
        return self.state in (GameState.PLAY, GameState.RESULT)
