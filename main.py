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
from typing import Optional, Tuple

import cv2

import config as cfg
import fx as fx_module
import render
from game import Game, GameState
from hand_tracker import HandTracker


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
    if os.path.isdir(plugins) and not os.path.exists(os.path.join(plugins, "libqwayland.so")):
        os.environ["QT_QPA_PLATFORM"] = "xcb"


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Paper Plane: throw a paper plane with hand gestures (MediaPipe Hands).")
    parser.add_argument("--camera", type=int, default=cfg.CAMERA_INDEX,
                        help="webcam index for cv2.VideoCapture (default: %(default)s)")
    parser.add_argument("--video", type=str, default=None,
                        help="path to a video file used instead of the webcam")
    parser.add_argument("--no-fx", action="store_true",
                        help="disable decorative sine effects (gameplay is identical)")
    parser.add_argument("--selftest", action="store_true",
                        help="run the synthetic self-test without camera or window")
    return parser.parse_args(argv)


def open_capture(args: argparse.Namespace) -> Tuple[Optional[cv2.VideoCapture], bool]:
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

    def __init__(self, args: argparse.Namespace, cap: cv2.VideoCapture,
                 is_video: bool) -> None:
        self.args = args
        self.cap = cap
        self.is_video = is_video
        self.game = Game()
        self.game.fx_enabled = not args.no_fx
        self.tracker = HandTracker()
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

    def _read_frame(self) -> Optional[object]:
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
        cv2.namedWindow(cfg.WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        while self.running:
            dt = self._frame_dt()
            raw = self._read_frame()
            if raw is None and self.read_failures >= cfg.MAX_READ_FAILURES:
                print("error: camera/video read failed repeatedly; exiting", file=sys.stderr)
                return 2
            camera_frame = render.fit_to_canvas(raw) if raw is not None else None

            hand = self.tracker.track(camera_frame) if camera_frame is not None else None
            if not self.game.paused:
                self.game.update(hand, dt)

            fx_active = self.fx if self.game.fx_enabled else None
            pulse = fx_module.pulse(self.game.clock) if fx_active is not None else 0.5
            if fx_active is not None:
                fx_active.update(dt, self.game.current_wind)

            canvas = render.draw_frame(self.game, camera_frame, hand, fx_active, pulse)
            cv2.imshow(cfg.WINDOW_NAME, canvas)
            self._handle_key(cv2.waitKey(1) & 0xFF)
        return 0

    def _handle_key(self, key: int) -> None:
        """Handle one keyboard event."""
        if key in (ord("q"), 27):            # q / ESC quit
            self.running = False
        elif key == ord("p"):               # pause toggle
            self.game.paused = not self.game.paused
        elif key == ord("r"):               # restart
            self.game.restart()
        elif key == ord("f"):               # toggle fx
            self.game.fx_enabled = not self.game.fx_enabled
        elif key == 32:                     # SPACE
            if self.game.state == GameState.INTRO:
                self.game.begin()
            elif self.game.state == GameState.RESULT:
                self.game.skip_result()

    def close(self) -> None:
        """Release camera, tracker and windows."""
        if self.cap is not None:
            self.cap.release()
        self.tracker.close()
        cv2.destroyAllWindows()


def main(argv: Optional[list] = None) -> int:
    """Program entry point."""
    args = parse_args(argv)
    if args.selftest:
        import selftest
        return selftest.run_selftest()

    ensure_qt_platform_available()
    cap, is_video = open_capture(args)
    if cap is None:
        source = args.video if args.video else f"camera {args.camera}"
        print(f"error: could not open {source}; use --selftest without a camera", file=sys.stderr)
        return 2
    app = App(args, cap, is_video)
    try:
        return app.run()
    finally:
        app.close()


if __name__ == "__main__":
    sys.exit(main())
