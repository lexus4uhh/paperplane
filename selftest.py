"""Camera-less self-test: synthetic landmarks through the real controller/physics.

Run with ``python main.py --selftest``.  No camera and no window are opened.
Synthetic landmark sequences are fed into the real ``ThrowController`` and the
real physics.  Cases:

  (a) perfect throw               -> HIT
  (b) off-angle throw             -> MISS
  (c) slow release                -> TOO SLOW, no launch
  (d) hand lost 5 frames in WINDUP (wind-up survives within the timeout)
      and hand lost during FLY     (flight unaffected, result recorded)

Exit code 0 means HIT and MISS are both achievable, the slow release was
rejected and both hand-loss checks behaved as specified.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple

import numpy as np

import config as cfg
import physics
from control import ControlState, ReleaseEvent, ThrowController
from hand_tracker import Hand
from game import Game, GameState

# Synthetic frame rate and timing.
TEST_FPS = 30.0
TEST_DT = 1.0 / TEST_FPS

# Pinch values (palm units) used by the synthetic hand.
PINCH_CLOSED_VALUE = 0.10     # < PINCH_CLOSED (0.30): fingers pinched
PINCH_OPEN_VALUE = 0.80       # > PINCH_OPEN (0.45): fingers opened

# Grip/wind-up geometry of the synthetic sequences (palm units).
GRIP_FRAMES_SYNTH = 6
WINDUP_FRAMES = 6
WINDUP_STEP = (-0.04, 0.04)   # back/down per frame; 6 frames = 0.34 palm units > 0.25
SWING_CLOSED_FRAMES = 4       # forward/up frames with fingers still closed
LOST_FRAMES = 5               # hand-loss frames during WINDUP (5/30 = 0.167 s < 0.30 s)


def make_hand(tip_x: float, tip_y: float, pinch: float) -> Hand:
    """Build a synthetic normalised hand with p8 at (tip_x, tip_y).

    Only the landmarks read by the controller are meaningful: the index tip
    p8 at (tip_x, tip_y) and the thumb tip p4 at distance ``pinch`` from it
    (so ``dist(p4, p8) / palm == pinch``).  The wrist is the origin and the
    palm reference p12 sits one palm unit away.
    """
    points = np.zeros((21, 2), dtype=float)
    points[cfg.INDEX_TIP_IDX] = (tip_x, tip_y)
    points[cfg.THUMB_TIP_IDX] = (tip_x + pinch, tip_y)
    points[cfg.PALM_END_IDX] = (0.0, 1.0)
    return Hand.from_normalized(points, palm_px=100.0, wrist_px=(640.0, 360.0))


def swing_step_for(power: float, angle_deg: float) -> Tuple[float, float]:
    """Return the per-frame index-tip step producing the requested release.

    Speed maps linearly to power via ``speed_to_power``; the direction is the
    requested angle above horizontal (image y points down).  A constant step
    gives a clean velocity estimate no matter how many samples fall inside
    ``VELOCITY_WINDOW``.
    """
    speed = cfg.RELEASE_MIN_SPEED + power * (cfg.RELEASE_MAX_SPEED - cfg.RELEASE_MIN_SPEED)
    per_frame = speed * TEST_DT
    angle = math.radians(angle_deg)
    return per_frame * math.cos(angle), -per_frame * math.sin(angle)


def build_sequence(power: float, angle_deg: float,
                   swing_closed_frames: int = SWING_CLOSED_FRAMES,
                   lost_frames: int = 0,
                   windup_frames: int = WINDUP_FRAMES) -> List[Optional[Hand]]:
    """Build a full synthetic sequence: grip, wind-up, [loss], swing, release.

    The forward/up swing starts with fingers still closed for
    ``swing_closed_frames`` frames so the velocity window is filled with pure
    swing samples before the pinch opens on the following frame.
    """
    frames: List[Optional[Hand]] = []
    x, y = 0.0, 0.0
    for _ in range(GRIP_FRAMES_SYNTH):
        frames.append(make_hand(x, y, PINCH_CLOSED_VALUE))
    for _ in range(windup_frames):
        x += WINDUP_STEP[0]
        y += WINDUP_STEP[1]
        frames.append(make_hand(x, y, PINCH_CLOSED_VALUE))
    frames.extend([None] * lost_frames)
    sx, sy = swing_step_for(power, angle_deg)
    for _ in range(swing_closed_frames):
        x += sx
        y += sy
        frames.append(make_hand(x, y, PINCH_CLOSED_VALUE))
    for _ in range(2):
        x += sx
        y += sy
        frames.append(make_hand(x, y, PINCH_OPEN_VALUE))
    return frames


def feed_controller(frames: List[Optional[Hand]],
                    controller: Optional[ThrowController] = None
                    ) -> Tuple[ThrowController, Optional[ReleaseEvent], List[ControlState]]:
    """Feed frames into a controller at TEST_FPS; return it, the first event and states."""
    ctrl = controller if controller is not None else ThrowController()
    now = 0.0
    event: Optional[ReleaseEvent] = None
    states: List[ControlState] = []
    for hand in frames:
        got = ctrl.update(hand, now)
        if got is not None and event is None:
            event = got
        states.append(ctrl.state)
        now += TEST_DT
    return ctrl, event, states


def _report_case(event: ReleaseEvent, plane: physics.Plane) -> None:
    """Print the standard metrics line for a launched throw."""
    s = cfg.UI_STRINGS
    hit = plane.outcome == physics.OUTCOME_GROUND and physics.is_hit(plane.x)
    print(s["selftest_metrics"].format(
        power=f"{event.power:.3f}",
        angle=f"{event.aim_angle_deg:.1f}",
        v0=f"{physics.power_to_v0(event.power):.1f}",
        wind=f"{plane.wind_x:+.1f}",
        landing=f"{plane.x:.1f}",
        error=f"{physics.landing_error_m(plane.x):.3f}",
        status=s["result_hit"] if hit else s["result_miss"]))


def case_a_perfect() -> bool:
    """Case (a): regular swing at 35 deg / power 0.25 with zero wind -> HIT."""
    s = cfg.UI_STRINGS
    print("\n" + s["selftest_case_a"])
    frames = build_sequence(power=0.25, angle_deg=35.0)
    _ctrl, event, _states = feed_controller(frames)
    if event is None:
        print("  ERROR: no release emitted")
        return False
    plane = physics.simulate_flight(event.power, event.aim_angle_deg, 0.0)
    _report_case(event, plane)
    return plane.outcome == physics.OUTCOME_GROUND and physics.is_hit(plane.x)


def case_b_off_angle() -> bool:
    """Case (b): same speed but swung steeply at 55 deg -> MISS."""
    s = cfg.UI_STRINGS
    print("\n" + s["selftest_case_b"])
    frames = build_sequence(power=0.25, angle_deg=55.0)
    _ctrl, event, _states = feed_controller(frames)
    if event is None:
        print("  ERROR: no release emitted")
        return False
    plane = physics.simulate_flight(event.power, event.aim_angle_deg, 0.0)
    _report_case(event, plane)
    hit = plane.outcome == physics.OUTCOME_GROUND and physics.is_hit(plane.x)
    return not hit


def case_c_slow() -> bool:
    """Case (c): wind-up, then fingers open during a slow forward drift -> TOO SLOW."""
    s = cfg.UI_STRINGS
    print("\n" + s["selftest_case_c"])
    game = Game(rng=random.Random(12345))
    game.begin()
    frames: List[Optional[Hand]] = []
    x, y = 0.0, 0.0
    for _ in range(GRIP_FRAMES_SYNTH):
        frames.append(make_hand(x, y, PINCH_CLOSED_VALUE))
    for _ in range(WINDUP_FRAMES):
        x += WINDUP_STEP[0]
        y += WINDUP_STEP[1]
        frames.append(make_hand(x, y, PINCH_CLOSED_VALUE))
    slow_speed = 0.20 * cfg.RELEASE_MIN_SPEED
    per_frame = slow_speed * TEST_DT
    for _ in range(8):
        x += per_frame
        y -= per_frame
        frames.append(make_hand(x, y, PINCH_OPEN_VALUE))

    launched = False
    saw_hold_after_cancel = False
    now = 0.0
    for hand in frames:
        game.update(hand, TEST_DT)
        if game.state == GameState.FLY or game.plane is not None:
            launched = True
        # The cancel rule puts the controller back into HOLD and sets the
        # TOO SLOW message on the same frame.  If the fingers stay open, the
        # following frame legitimately drops HOLD -> IDLE, so the rejection is
        # detected on the cancel frame rather than on the final frame.
        if (game.controller.state == ControlState.HOLD
                and game.controller.message == s["too_slow"]):
            saw_hold_after_cancel = True
        now += TEST_DT
    message = game.controller.active_message(now) or ""
    rejected = (not launched and game.state == GameState.PLAY
                and saw_hold_after_cancel
                and message == s["too_slow"])
    print(s["selftest_rejected"].format(
        reason=s["too_slow"] if rejected else (message or "no message"), message=message))
    print(s["selftest_no_launch"].format(
        state=game.state.name, launched=str(launched).lower()))
    return rejected


def case_d_hand_loss() -> bool:
    """Case (d): 5 lost frames during WINDUP survive; hand lost during FLY is harmless."""
    s = cfg.UI_STRINGS
    print("\n" + s["selftest_case_d"])
    frames = build_sequence(power=0.25, angle_deg=35.0, lost_frames=LOST_FRAMES)
    ctrl = ThrowController()
    event: Optional[ReleaseEvent] = None
    state_while_lost: Optional[ControlState] = None
    state_on_return: Optional[ControlState] = None
    progress_on_return = 0.0
    last_lost_index = GRIP_FRAMES_SYNTH + WINDUP_FRAMES + LOST_FRAMES - 1
    now = 0.0
    for index, hand in enumerate(frames):
        got = ctrl.update(hand, now)
        if got is not None and event is None:
            event = got
        if index == last_lost_index:
            state_while_lost, progress_on_return = ctrl.state, ctrl.windup_progress
        elif index == last_lost_index + 1:
            state_on_return, progress_on_return = ctrl.state, ctrl.windup_progress
        now += TEST_DT
    windup_survived = (state_while_lost == ControlState.WINDUP
                       and state_on_return == ControlState.WINDUP)
    print(s["selftest_windup_survives"].format(
        frames=LOST_FRAMES,
        state=(state_on_return.name if state_on_return else "n/a"),
        progress=progress_on_return))
    if event is None:
        print("  ERROR: no release after the wind-up survived")
        return False

    # Part 2: hand lost during FLY.  Run a real Game flight with hand=None on
    # every frame and compare it with a reference plane stepped identically.
    game = Game(rng=random.Random(12345))
    game.begin()
    game.current_wind = 0.0
    game.state = GameState.FLY
    game.plane = physics.Plane.launched(event.power, event.aim_angle_deg, 0.0)
    game.release_pending = event
    reference = physics.Plane.launched(event.power, event.aim_angle_deg, 0.0)
    while game.state == GameState.FLY:
        game.update(None, TEST_DT)
        if reference.flying:
            reference.step(TEST_DT)
    recorded = game.last_throw
    flight_ok = (recorded is not None and recorded.outcome == physics.OUTCOME_GROUND
                 and abs(recorded.landing_x - reference.x) < 1e-6
                 and len(game.throws) == 1)
    print(s["selftest_flight_survives"].format(
        outcome=recorded.outcome if recorded else "none",
        landing=recorded.landing_x if recorded else float("nan"),
        throws=len(game.throws), state=game.state.name))
    print(f"  reference landing_x={reference.x:.3f} (flight with no hand is identical)")
    return windup_survived and flight_ok


def run_selftest() -> int:
    """Run all self-test cases, print a report and return the exit code."""
    s = cfg.UI_STRINGS
    print(s["selftest_header"])
    hit_ok = case_a_perfect()
    miss_ok = case_b_off_angle()
    slow_ok = case_c_slow()
    loss_ok = case_d_hand_loss()
    print("\n" + s["selftest_summary"].format(
        hit=hit_ok, miss=miss_ok, slow=slow_ok, loss=loss_ok))
    passed = hit_ok and miss_ok and slow_ok and loss_ok
    print(s["selftest_pass"] if passed else s["selftest_fail"])
    return 0 if passed else 1
