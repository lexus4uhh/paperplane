"""Regression tests for gesture coordinates, flight timing and scoring."""
import unittest

import config as cfg
import physics
import render
from control import ThrowController
from game import Game, GameState
from selftest import TEST_DT, build_sequence, make_hand


class GameTests(unittest.TestCase):
    def test_whole_hand_swing(self):
        for scale in (70, 180):
            ctrl = ThrowController()
            events = []
            for i, sample in enumerate(build_sequence(0.25, 35)):
                x, y = sample.index_tip
                hand = make_hand(0, -0.8, sample.pinch)
                hand.palm_px = scale
                hand.wrist_px = (640 + x * scale, 360 + y * scale)
                event = ctrl.update(hand, i * TEST_DT)
                if event:
                    events.append(event)
            self.assertEqual(len(events), 1)
            self.assertAlmostEqual(events[0].power, 0.25)
            self.assertAlmostEqual(events[0].aim_angle_deg, 35)

    def test_prediction_at_different_frame_rates(self):
        for power, angle, wind in [(0.24, 35, 80), (0.25, 35, -80), (1, 60, 0)]:
            arc = physics.predicted_arc(power, angle, wind)
            self.assertEqual(arc[0], (physics.launch_x(), physics.launch_y()))
            for fps in (15, 24, 30, 60, 90, 120):
                plane = physics.Plane.launched(power, angle, wind)
                for _ in range(int(cfg.MAX_FLIGHT_TIME * fps) + 2):
                    plane.step(1 / fps)
                    if not plane.flying:
                        break
                self.assertFalse(plane.flying)
                self.assertEqual(arc[-1], (plane.x, plane.y))

    def test_long_arc_keeps_launch_point(self):
        from unittest.mock import patch
        with patch.object(cfg, "TRAIL_MAX_POINTS", 5):
            arc = physics.predicted_arc(0.25, 35, 0)
            self.assertGreater(len(arc), 5)
            self.assertEqual(arc[0], (physics.launch_x(), physics.launch_y()))

    def test_no_landing(self):
        game = Game(demo=True)
        game.begin()
        game.controller.preview_power = 1
        game.controller.preview_angle_deg = 60
        for _ in range(3):
            game.demo_key(32)
            for _ in range(600):
                game.update(None, TEST_DT)
                if game.state == GameState.RESULT:
                    break
            self.assertEqual(game.last_throw.outcome, physics.OUTCOME_OUT)
            render.draw_frame(game, None, None)
            game.demo_key(32)
        self.assertEqual(game.state, GameState.FINAL)
        self.assertIsNone(game.best_throw)
        self.assertIsNone(game.average_error)
        self.assertEqual(game.hits, 0)
        render.draw_frame(game, None, None)

    def test_restart_unpauses(self):
        game = Game()
        game.paused = True
        game.restart()
        self.assertFalse(game.paused)
        self.assertEqual(game.state, GameState.PLAY)
