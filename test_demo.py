"""Camera-free regression tests for the presentation mode."""

import unittest
from unittest.mock import patch

import config as cfg
import main
import render
from game import GameState


class DemoTest(unittest.TestCase):
    def setUp(self):
        self.app = main.App(main.parse_args(["--demo"]), None, False)
        self.game = self.app.game
        self.app.records = unittest.mock.Mock()

    def test_rounds(self):
        for i, wind in enumerate((0, cfg.WIND_RANGE_PX_S2, -cfg.WIND_RANGE_PX_S2)):
            self.assertEqual(self.game.current_wind, wind)
            self.assertEqual(self.game.state, GameState.PLAY)
            render.draw_frame(self.game, None, None)
            self.app._handle_key(32)
            self.assertEqual(self.game.state, GameState.FLY)
            self.app._handle_key(32)
            for _ in range(600):
                self.game.update(None, 1 / 60)
                if self.game.state == GameState.RESULT:
                    break
            self.assertEqual(self.game.state, GameState.RESULT)
            self.assertEqual(len(self.game.throws), i + 1)
            self.assertAlmostEqual(
                self.game.last_throw.landing_x, (965.1, 1031.4, 901.3)[i], delta=0.1
            )
            render.draw_frame(self.game, None, None)
            self.app._handle_key(32)
        self.assertEqual(self.game.state, GameState.FINAL)
        render.draw_frame(self.game, None, None)
        self.app._handle_key(ord("r"))
        self.assertEqual(self.game.throws, [])
        self.assertEqual(self.game.current_wind, 0)

    def test_controls(self):
        for key in "dw":
            self.app._handle_key(ord(key))
        ctrl = self.game.controller
        self.assertEqual((ctrl.preview_power, ctrl.preview_angle_deg), (0.26, 36))
        for key in "p as":
            self.app._handle_key(ord(key))
        self.assertEqual(self.game.state, GameState.PLAY)
        self.assertEqual((ctrl.preview_power, ctrl.preview_angle_deg), (0.26, 36))
        for key in "pas ":
            self.app._handle_key(ord(key))
        self.assertEqual(self.game.release_pending.power, 0.25)
        self.assertEqual(self.game.release_pending.aim_angle_deg, 35)

    def test_no_camera(self):
        with (
            patch("main.display_ready", return_value=True),
            patch("main.open_capture") as capture,
            patch("main.HandTracker") as tracker,
            patch("cv2.getWindowProperty", return_value=1),
            patch("cv2.resizeWindow"),
            patch("cv2.namedWindow"),
            patch("cv2.imshow"),
            patch("cv2.destroyAllWindows"),
            patch("cv2.waitKey", side_effect=[32, 27]),
        ):
            self.assertEqual(main.main(["--demo"]), 0)
            capture.assert_not_called()
            tracker.assert_not_called()
