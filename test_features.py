import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import config as cfg
import main
import physics
import render
from control import ThrowController
from experiment import gesture
from game import GameState
from records import Records
from selftest import make_hand


def throw(g):
    g.demo_key(32)
    for _ in range(600):
        g.update(None, 1 / 30)
        if g.state == GameState.RESULT:
            return
    raise AssertionError("Flight failed to end")


class Features(unittest.TestCase):
    def setUp(self):
        self.app = main.App(main.parse_args(["--demo"]), None, False)
        self.g = self.app.game
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.app.records = Records(folder.name)
        self.g.record = 0

    def keys(self, keys):
        for k in keys:
            self.app._handle_key(ord(k))

    def test_training(self):
        self.keys("m1th ")
        self.assertTrue(self.g.practice)
        self.assertFalse(self.g.tutorial)
        for i in range(1, 11):
            self.assertEqual(self.g.throw_number, i)
            self.assertEqual(self.g.current_wind, 0)
            throw(self.g)
            self.keys(" ")
        self.assertEqual(self.g.state, GameState.PLAY)
        self.assertEqual(self.app.records.read(self.g), 0)

    def test_scores(self):
        for key, width in zip("123", (96, 64, 40)):
            for offset, points in ((0, 100), (width, 50), (width + 0.1, 0)):
                self.keys("m" + key + "  ")
                g = self.g
                g.plane.x = physics.landing_zone_center() + offset
                g._finish_throw(physics.OUTCOME_GROUND)
                self.assertEqual(g.score, points)

    def test_records(self):
        for _ in range(3):
            throw(self.g)
            self.keys(" ")
        store = self.app.records
        self.assertEqual(store.read(self.g), 150)
        self.keys("m3")
        self.assertEqual(self.g.record, 0)
        self.keys("2")
        self.assertEqual(self.g.record, 150)
        self.g.demo = False
        self.assertEqual(store.read(self.g), 0)
        store.path(self.g).write_text("bad")
        self.assertEqual(store.read(self.g), 0)

    def test_calibration(self):
        ctrl = ThrowController()
        for i in range(3):
            ctrl.update(make_hand(0, 0, 0.26), i / 30)
        self.assertAlmostEqual(ctrl.open_threshold, 0.54)
        for fps in (15, 30, 60):
            self.assertEqual(len(gesture(fps, 70, 0)), 1)
            self.assertFalse(gesture(fps, 70, 0, False))

    def test_offline(self):
        app = main.App(main.parse_args([]), None, False)
        self.assertTrue(app.game.camera_lost)
        with (
            patch("main.open_capture", return_value=(Mock(), False)),
            patch("main.HandTracker"),
        ):
            app._handle_key(ord("c"))
        self.assertFalse(app.game.camera_lost)
        self.assertIn("light", app.camera_hint(None, np.zeros((100, 100, 3))))
        app._handle_key(ord("k"))
        self.assertTrue(app.game.demo)
        self.assertIsNone(app.cap)

    def test_disconnect(self):
        cap = Mock()
        cap.read.return_value = (False, None)
        with patch("main.HandTracker"):
            app = main.App(main.parse_args([]), cap, False)
        with (
            patch("cv2.namedWindow"),
            patch("cv2.resizeWindow"),
            patch("cv2.imshow"),
            patch("cv2.getWindowProperty", return_value=1),
            patch("cv2.waitKey", side_effect=[-1] * (cfg.MAX_READ_FAILURES - 1) + [27]),
        ):
            app.run()
        self.assertTrue(app.game.camera_lost)
        cap.release.assert_called_once()

    def test_screens(self):
        with patch("cv2.setWindowProperty") as mode:
            self.keys("xx")
            self.assertEqual(mode.call_count, 2)
        for k in "mh  ppr":
            self.keys(k)
            frame = render.draw_frame(self.g, None, None)
            self.assertEqual(frame.shape, (720, 1280, 3))
