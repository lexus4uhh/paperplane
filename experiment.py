"""Reproduce the two experiments used in the defence materials."""

import random
from statistics import mean

import physics
from control import ThrowController
from selftest import build_sequence, make_hand


def gesture(fps, scale, seed, swing=True):
    rng = random.Random(seed)
    ctrl = ThrowController()
    releases = []
    # Move the wrist and keep the finger pose fixed, except for the pinch.
    for i, sample in enumerate(build_sequence(0.25, 35)):
        x, y = sample.index_tip if swing else (0, 0)
        hand = make_hand(0, -0.8, sample.pinch)
        hand.palm_px = scale
        hand.wrist_px = (
            640 + x * scale + rng.uniform(-1, 1),
            360 + y * scale + rng.uniform(-1, 1),
        )
        event = ctrl.update(hand, i / fps)
        if event:
            releases.append(event)
    return releases


if __name__ == "__main__":
    for power, wind in ((0.25, 0), (0.25, 80), (0.25, -80), (0.24, 80)):
        p = physics.simulate_flight(power, 35, wind)
        print(
            f"{power:.0%} {wind:+}  x={p.x:.2f}  error={physics.landing_error_m(p.x):.3f} m"
        )
    for fps in (15, 30, 60):
        tests = [(scale, seed) for scale in (70, 120, 180) for seed in range(50)]
        events = [gesture(fps, *trial) for trial in tests]
        false = sum(bool(gesture(fps, *trial, swing=False)) for trial in tests)
        angles = [abs(e[0].aim_angle_deg - 35) for e in events if len(e) == 1]
        print(
            f"{fps} FPS  single={len(angles)}/150  false={false}/150  "
            f"mean angle error={mean(angles):.2f} deg"
        )
