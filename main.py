"""Entry point: CLI parsing, main loop and self-test dispatch.

Usage:
    python main.py                    # webcam game (camera 0)
    python main.py --camera 1         # another camera index
    python main.py --video clip.mp4   # use a video file instead of a webcam
    python main.py --no-fx            # disable decorative sine effects
    python main.py --selftest         # synthetic, camera-less self-test
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2

import config as cfg
import fx as fx_module
import render
from game import LEVELS, Game, GameState
from hand_tracker import HandTracker
from records import Records


def ensure_qt_platform_available() -> None:
    """Avoid a Qt abort when the session's platform plugin is not bundled.

    OpenCV's pip wheel bundles Qt5 with only the ``xcb`` platform plugin.  On a
    Wayland session ``QT_QPA_PLATFORM=wayland`` makes Qt abort before any window
    appears, so fall back to XWayland (``xcb``) when the bundled plugin is
    missing.  An existing ``QT_QPA_PLATFORM`` is only replaced in that case.
    """
    current = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    if current not in ("", "wayland"):
        return
    plugins = os.path.join(os.path.dirname(cv2.__file__), "qt", "plugins", "platforms")
    if os.path.isdir(plugins) and not os.path.exists(
        os.path.join(plugins, "libqwayland.so")
    ):
        os.environ["QT_QPA_PLATFORM"] = "xcb"


def display_ready():
    """Qt aborts the process if X11 cannot open. Probe it before namedWindow."""
    if not sys.platform.startswith("linux") or os.getenv("QT_QPA_PLATFORM") != "xcb":
        return True
    import ctypes

    try:
        x11 = ctypes.CDLL("libX11.so.6")
    except OSError:
        return False
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    display = x11.XOpenDisplay(None)
    if not display:
        return False
    x11.XCloseDisplay(display)
    return True


def parse_args(argv: list | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Paper Plane: throw a paper plane with hand gestures (MediaPipe Hands)."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--demo", action="store_true", help="keyboard game without a camera"
    )
    source.add_argument(
        "--camera",
        type=int,
        default=cfg.CAMERA_INDEX,
        help="webcam index for cv2.VideoCapture (default: %(default)s)",
    )
    source.add_argument(
        "--video",
        type=str,
        default=None,
        help="path to a video file used instead of the webcam",
    )
    parser.add_argument(
        "--practice", action="store_true", help="unlimited throws without wind"
    )
    parser.add_argument("--level", choices=LEVELS, default="Normal")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument(
        "--no-fx",
        action="store_true",
        help="disable decorative sine effects (gameplay is identical)",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="run the synthetic self-test without camera or window",
    )
    return parser.parse_args(argv)


def open_capture(args: argparse.Namespace) -> tuple[cv2.VideoCapture | None, bool]:
    """Open the webcam or video source.  Returns (capture, is_video_file)."""
    if args.video:
        cap = cv2.VideoCapture(args.video)
        return (cap if cap.isOpened() else None), True
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        return None, False
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, cfg.PREFERRED_FPS)
    return cap, False


class App:
    """Owns the capture, tracker, game and effects for the interactive loop."""

    def __init__(
        self, args: argparse.Namespace, cap: cv2.VideoCapture | None, is_video: bool
    ) -> None:
        self.args = args
        self.cap = cap
        self.is_video = is_video
        self.game = Game(demo=args.demo)
        self.records = Records()
        self.game.level = args.level
        self.game.practice = args.practice
        self.game.record = self.records.read(self.game)
        self.fullscreen = False
        if args.demo:
            self.game.begin()
        self.game.fx_enabled = not args.no_fx
        self.tracker = None if cap is None else HandTracker()
        self.game.camera_lost = cap is None and not args.demo
        self.fx = fx_module.Fx()
        self.last_time = time.perf_counter()
        self.running = True
        self.read_failures = 0

    def _frame_dt(self) -> float:
        """Return a clamped real-time delta in seconds since the previous frame."""
        now = time.perf_counter()
        dt = now - self.last_time
        self.last_time = now
        return max(cfg.MIN_FRAME_DT, min(cfg.MAX_FRAME_DT, dt))

    def _read_frame(self) -> object | None:
        """Read one frame; mirror it for the selfie view, loop video files, tolerate failures."""
        ok, frame = self.cap.read()
        if not ok and self.is_video and cfg.VIDEO_LOOP:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        if not ok:
            self.read_failures += 1
            return None
        self.read_failures = 0
        if cfg.MIRROR_CAMERA and not self.is_video:
            # Horizontal flip so the webcam preview reads like a mirror; applied
            # before letterboxing and tracking so the hand skeleton matches the
            # image.  Video files keep their real orientation.
            frame = cv2.flip(frame, 1)
        return frame

    def run(self) -> int:
        """Run the interactive main loop until quit.  Returns an exit code."""
        cv2.namedWindow(cfg.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(cfg.WINDOW_NAME, cfg.FRAME_WIDTH, cfg.FRAME_HEIGHT)
        if self.args.fullscreen:
            self.toggle_fullscreen()
        while self.running:
            dt = self._frame_dt()
            raw = self._read_frame() if self.cap is not None else None
            if raw is None and self.read_failures >= cfg.MAX_READ_FAILURES:
                self.cap.release()
                self.cap = None
                self.read_failures = 0
                self.game.camera_lost = True
            camera_frame = render.fit_to_canvas(raw) if raw is not None else None

            hand = (
                self.tracker.track(camera_frame) if camera_frame is not None else None
            )
            self.game.hint = self.camera_hint(hand, camera_frame)
            if not self.game.tutorial:
                self.game.update(hand, dt)
            self.check_score()

            fx_active = self.fx if self.game.fx_enabled else None
            pulse = fx_module.pulse(self.game.clock) if fx_active is not None else 0.5
            if fx_active is not None and not self.game.paused:
                fx_active.update(dt, self.game.current_wind)

            canvas = render.draw_frame(self.game, camera_frame, hand, fx_active, pulse)
            cv2.imshow(cfg.WINDOW_NAME, canvas)
            self._handle_key(cv2.waitKey(16 if self.cap is None else 1) & 0xFF)
            if (
                self.running
                and cv2.getWindowProperty(cfg.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
            ):
                self.running = False
        return 0

    def camera_hint(self, hand, frame):
        if self.game.demo:
            return ""
        if self.game.camera_lost:
            return "Camera offline    C retry    K keyboard"
        if frame is None:
            return "Waiting for camera..."
        if hand is None:
            if frame[::20, ::20].mean() < 45:
                return "More light needed - face a light source"
            return "Show your whole hand in the camera"
        if hand.palm_px < 55:
            return "Move closer to the camera"
        return ""

    def check_score(self):
        if self.game.complete and not self.game.save_failed and not self.is_video:
            self.records.finish(self.game)

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        mode = cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(cfg.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, mode)

    def keyboard_mode(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.tracker is not None:
            self.tracker.close()
            self.tracker = None
        self.is_video = False
        self.args.demo = self.game.demo = True
        self.game.camera_lost = False
        self.game.record = self.records.read(self.game)
        self.game.restart()

    def _handle_key(self, key: int) -> None:
        g = self.game
        if key in (ord("q"), 27):
            self.running = False
        elif key == ord("x"):
            self.toggle_fullscreen()
        elif key == ord("f"):
            g.fx_enabled = not g.fx_enabled
        elif key == ord("m"):
            g.reset_to_intro()
        elif key == ord("h"):
            g.tutorial = not g.tutorial
            if not g.demo and g.state == GameState.PLAY:
                g.controller.reset()
        elif key == ord("c") and g.camera_lost:
            self.cap, self.is_video = open_capture(self.args)
            g.camera_lost = self.cap is None
            if self.cap is not None:
                if self.tracker is None:
                    self.tracker = HandTracker()
                g.controller.reset()
        elif key == ord("k") and not g.demo:
            self.keyboard_mode()
        elif g.tutorial:
            if key == 32:
                g.tutorial = False
                g.begin()
        elif g.state == GameState.INTRO:
            if key in (49, 50, 51):
                g.level = list(LEVELS)[key - 49]
                g.record = self.records.read(g)
            elif key == ord("t"):
                g.practice = not g.practice
            elif key == 32:
                g.begin()
        elif key == ord("p"):
            g.paused = not g.paused
            if not g.demo and g.state == GameState.PLAY:
                g.controller.reset()
        elif key == ord("r"):
            g.restart()
        elif g.demo:
            g.demo_key(key)
        elif key == 32 and not g.paused:
            g.skip_result()
        self.check_score()

    def close(self) -> None:
        """Release camera, tracker and windows."""
        if self.cap is not None:
            self.cap.release()
        if self.tracker is not None:
            self.tracker.close()
        cv2.destroyAllWindows()


def main(argv: list | None = None) -> int:
    """Program entry point."""
    args = parse_args(argv)
    if args.selftest:
        import selftest

        return selftest.run_selftest()

    ensure_qt_platform_available()
    if not display_ready():
        print(
            "No X11 display. Start from a desktop session or use --selftest.",
            file=sys.stderr,
        )
        return 2
    cap, is_video = (None, False) if args.demo else open_capture(args)
    if cap is None and args.video:
        source = args.video if args.video else f"camera {args.camera}"
        print(
            f"error: could not open {source}; use --demo to play without a camera",
            file=sys.stderr,
        )
        return 2
    app = App(args, cap, is_video)
    try:
        return app.run()
    finally:
        app.close()


if __name__ == "__main__":
    sys.exit(main())
