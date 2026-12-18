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
from typing import List, Optional

import config as cfg
import physics
from control import ControlState, ReleaseEvent, ThrowController
from hand_tracker import Hand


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
    hit: bool             # True when the landing was inside the zone


class Game:
    """Owns the controller, the plane, the score and the state machine."""

    def __init__(self, rng: Optional[random.Random] = None) -> None:
        self.rng = rng if rng is not None else random.Random()
        self.controller = ThrowController()
        self.clock = 0.0
        self.paused = False
        self.fx_enabled = True
        self.hand: Optional[Hand] = None      # last observed hand, for drawing only
        self.hand_present = False             # whether a hand was seen this frame
        self.reset_to_intro()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def reset_to_intro(self) -> None:
        """Reset everything and show the INTRO screen."""
        self.state = GameState.INTRO
        self.throws: List[ThrowResult] = []
        self.current_wind = 0.0
        self.plane: Optional[physics.Plane] = None
        self.last_throw: Optional[ThrowResult] = None
        self.result_timer = 0.0
        self.release_pending: Optional[ReleaseEvent] = None
        self.hand = None
        self.hand_present = False
        self.controller.reset()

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
        self.current_wind = physics.make_wind(self.rng)

    # ------------------------------------------------------------------
    # Main tick
    # ------------------------------------------------------------------
    def update(self, hand: Optional[Hand], dt: float) -> None:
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

    def _update_intro(self, hand: Optional[Hand]) -> None:
        """INTRO: a grip starts the game, otherwise wait for SPACE."""
        self.controller.update(hand, self.clock)
        if self.controller.state == ControlState.HOLD:
            self._start_round()

    def _update_play(self, hand: Optional[Hand]) -> None:
        """PLAY: run the controller; a release event launches the plane."""
        event = self.controller.update(hand, self.clock)
        if event is not None:
            self._launch(event)

    def _launch(self, event: ReleaseEvent) -> None:
        """Create the plane from a release event and enter FLY."""
        self.plane = physics.Plane.launched(event.power, event.aim_angle_deg, self.current_wind)
        self.release_pending = event
        self.state = GameState.FLY

    def _update_fly(self, hand: Optional[Hand], dt: float) -> None:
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
        result = ThrowResult(
            index=len(self.throws) + 1,
            wind=wind,
            power=power,
            angle_deg=angle,
            v0=physics.power_to_v0(power),
            landing_x=plane.x,
            outcome=outcome,
            error_m=physics.landing_error_m(plane.x),
            hit=(outcome == physics.OUTCOME_GROUND and physics.is_hit(plane.x)),
        )
        self.throws.append(result)
        self.last_throw = result
        self.result_timer = 0.0
        self.state = GameState.RESULT

    def _update_result(self, hand: Optional[Hand], dt: float) -> None:
        """RESULT: wait for a re-grip (next throw), SPACE on the last, or the timer."""
        self.result_timer += dt
        last_round = len(self.throws) >= cfg.THROWS_PER_GAME
        if last_round:
            if self.result_timer >= cfg.RESULT_TO_FINAL_DELAY:
                self.state = GameState.FINAL
            return
        self.controller.update(hand, self.clock)
        if self.controller.state == ControlState.HOLD:
            self._start_round()

    def skip_result(self) -> None:
        """SPACE in RESULT: advance to FINAL on the last throw (or stay otherwise)."""
        if self.state == GameState.RESULT and len(self.throws) >= cfg.THROWS_PER_GAME:
            self.state = GameState.FINAL

    # ------------------------------------------------------------------
    # Derived values for rendering
    # ------------------------------------------------------------------
    @property
    def throw_number(self) -> int:
        """1-based number of the throw currently played, in flight or just shown."""
        if self.state == GameState.RESULT and self.throws:
            return self.throws[-1].index
        return min(len(self.throws) + 1, cfg.THROWS_PER_GAME)

    @property
    def hits(self) -> int:
        """Number of HIT throws so far."""
        return sum(1 for t in self.throws if t.hit)

    @property
    def average_error(self) -> float:
        """Mean landing error in metres over the throws recorded so far."""
        if not self.throws:
            return 0.0
        return sum(t.error_m for t in self.throws) / len(self.throws)

    @property
    def best_throw(self) -> Optional[ThrowResult]:
        """Throw with the smallest error (ties resolved to the earliest)."""
        if not self.throws:
            return None
        return min(self.throws, key=lambda t: (t.error_m, t.index))

    @property
    def plane_in_hand(self) -> bool:
        """True while the player is holding the plane (HOLD or WINDUP)."""
        return (self.state == GameState.PLAY
                and self.controller.state in (ControlState.HOLD, ControlState.WINDUP))

    @property
    def winding_up(self) -> bool:
        """True while the controller is in WINDUP (preview arc visible)."""
        return (self.state == GameState.PLAY
                and self.controller.state == ControlState.WINDUP)

    @property
    def needs_hand(self) -> bool:
        """True in states where the player is expected to show a hand."""
        return self.state in (GameState.PLAY, GameState.RESULT)
