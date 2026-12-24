"""English interface and procedural mountain landscape for the 1280x720 canvas."""

import math
from functools import lru_cache

import cv2
import numpy as np

import config as cfg
import physics
from control import ControlState
from game import GameState
from hand_tracker import HAND_CONNECTIONS, Hand

Point = tuple[int, int]


# ==========================================================================
# Low-level helpers
# ==========================================================================
def fit_to_canvas(
    frame: np.ndarray, width: int = cfg.FRAME_WIDTH, height: int = cfg.FRAME_HEIGHT
) -> np.ndarray:
    """Letterbox a raw camera/video frame into the fixed game canvas size."""
    h, w = frame.shape[:2]
    scale = min(width / float(w), height / float(h))
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    off_x = (width - new_w) // 2
    off_y = (height - new_h) // 2
    canvas[off_y : off_y + new_h, off_x : off_x + new_w] = resized
    return canvas


def text(
    frame: np.ndarray,
    message: str,
    org: Point,
    scale: float,
    color,
    thickness: int = cfg.THICKNESS_TEXT,
) -> None:
    """Draw one line of ASCII text with the simple Hershey font."""
    cv2.putText(
        frame,
        message,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def text_size(
    message: str, scale: float, thickness: int = cfg.THICKNESS_TEXT
) -> tuple[int, int]:
    """Return (width, height) of a text string in pixels."""
    (w, h), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    return w, h


def text_centered(
    frame: np.ndarray,
    message: str,
    cx: int,
    y: int,
    scale: float,
    color,
    thickness: int = cfg.THICKNESS_TEXT,
) -> None:
    """Draw text horizontally centred on cx with baseline at y."""
    w, _ = text_size(message, scale, thickness)
    text(frame, message, (int(cx - w / 2), int(y)), scale, color, thickness)


def text_right(
    frame: np.ndarray,
    message: str,
    right_x: int,
    y: int,
    scale: float,
    color,
    thickness: int = cfg.THICKNESS_TEXT,
) -> None:
    """Draw text right-aligned so its right edge is at right_x with baseline at y."""
    w, _ = text_size(message, scale, thickness)
    text(frame, message, (int(right_x - w), int(y)), scale, color, thickness)


def bar(frame: np.ndarray, x: int, y: int, w: int, h: int, frac: float, color) -> None:
    """Draw a horizontal meter: background plus a filled fraction (0..1)."""
    cv2.rectangle(frame, (x, y), (x + w, y + h), cfg.COLOR_BAR_BG, -1)
    filled = int(max(0.0, min(1.0, frac)) * w)
    if filled > 0:
        cv2.rectangle(frame, (x, y), (x + filled, y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), cfg.COLOR_TEXT_DIM, 1)


# ==========================================================================
def draw_hand(frame: np.ndarray, hand: Hand) -> None:
    """Draw the tracked hand skeleton, landmarks and pinch line."""
    pts = hand.raw_px
    for a, b in HAND_CONNECTIONS:
        p1 = (int(pts[a][0]), int(pts[a][1]))
        p2 = (int(pts[b][0]), int(pts[b][1]))
        cv2.line(frame, p1, p2, cfg.COLOR_HAND, cfg.THICKNESS_HAND, cv2.LINE_AA)
    for px, py in pts:
        cv2.circle(
            frame, (int(px), int(py)), cfg.HAND_POINT_RADIUS, cfg.COLOR_HAND_POINT, -1
        )
    p4 = pts[cfg.THUMB_TIP_IDX]
    p8 = pts[cfg.INDEX_TIP_IDX]
    pinch_color = (
        cfg.COLOR_PINCH_LINE if hand.pinch < cfg.PINCH_CLOSED else cfg.COLOR_PINCH_OPEN
    )
    cv2.line(
        frame,
        (int(p4[0]), int(p4[1])),
        (int(p8[0]), int(p8[1])),
        pinch_color,
        2,
        cv2.LINE_AA,
    )


def _rotate_translate(
    local: np.ndarray, cx: float, cy: float, angle_deg: float
) -> np.ndarray:
    """Rotate local points by angle_deg above horizontal and translate to (cx, cy)."""
    theta = -math.radians(angle_deg)  # image y points down, so "up" is negative angle
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    pts = local @ rot.T
    pts[:, 0] += cx
    pts[:, 1] += cy
    return pts


def draw_plane(
    frame: np.ndarray,
    cx: float,
    cy: float,
    angle_deg: float,
    size: float = cfg.PLANE_SIZE,
) -> None:
    # Separate folds keep the dart readable even when it points down.
    shape = np.array(
        [
            (1.2, 0),
            (-1, -0.60),
            (-0.54, -0.04),
            (-0.48, 0.5),
            (-0.21, 0.26),
            (-0.85, 0.12),
        ]
    )
    pts = np.rint(_rotate_translate(shape * size, cx, cy, angle_deg)).astype(np.int32)
    for indices, color in [
        ([0, 1, 2], (255, 255, 255)),
        ([0, 2, 3], (171, 116, 75)),
        ([0, 3, 4], (214, 157, 92)),
        ([0, 5, 2], (255, 231, 199)),
    ]:
        cv2.fillConvexPoly(frame, pts[indices], color, cv2.LINE_AA)
    cv2.polylines(frame, [pts[[0,1,2,5,4,3]]], True, (106, 71, 39), 1, cv2.LINE_AA)


INK = (61, 38, 21)
MINT = (189, 244, 115)
WHITE = (255, 249, 235)
DIM = (218, 198, 169)
GOLD = (99, 208, 255)
CORAL = (126, 145, 255)
GROUND = int(physics.ground_y())


@lru_cache(maxsize=1)
def landscape():
    """Cache the still layers. Only the wind, clouds and aircraft move."""
    sky = np.linspace((121, 61, 33), (149, 193, 252), GROUND, dtype=np.uint8)
    frame = np.full((720, 1280, 3), INK, np.uint8)
    frame[:GROUND] = sky[:, None, :]
    for r, color in [
        (103, (168, 176, 242)),
        (87, (176, 208, 255)),
        (75, (197, 237, 255)),
    ]:
        cv2.circle(frame, (1000, 286), r, color, -1, cv2.LINE_AA)

    def polygon(path, color):
        cv2.fillPoly(frame, [np.int32(path)], color, cv2.LINE_AA)

    for x, y, w in [
        (-40, 300, 340),
        (330, 365, 370),
        (708, 281, 347),
        (1105, 353, 320),
        (1330, 246, 280),
    ]:
        polygon([(x - w, 570), (x, y), (x + w, 570)], (167, 139, 123))
        polygon(
            [(x, y), (x + w, 570), (x + 40, 570), (x + 60, y + 133), (x + 20, y + 94)],
            (157, 116, 98),
        )
        polygon(
            [
                (x - w * 0.25, y + (570 - y) * 0.25),
                (x, y),
                (x + w * 0.31, y + (570 - y) * 0.31),
                (x + 32, y + 45),
                (x + 18, y + 61),
                (x - 8, y + 34),
                (x - 37, y + 55),
            ],
            (231, 220, 207),
        )
    rng = np.random.default_rng(42)
    for i, color in enumerate([(145, 106, 82), (117, 88, 54), (88, 67, 34)]):
        ridge = [
            (
                x,
                int(
                    455
                    + i * 66
                    + 47 * math.sin(x / 143 + i * 2)
                    + rng.integers(-14, 14)
                ),
            )
            for x in range(0, 1321, 40)
        ]
        polygon(ridge + [(1320, GROUND), (0, GROUND)], color)
        if i:
            for x in range(0, 1280, 8):
                y = int(np.interp(x, *zip(*ridge))) + 6
                h = int(rng.integers(10, 25 + i * 12))
                polygon([(x - 9, y), (x, y - h), (x + 9, y)], color)
    cv2.line(frame, (0, GROUND), (1279, GROUND), (133, 179, 161), 2)
    return frame


def goal(frame, g):
    x, w = int(physics.landing_zone_center()), int(g.half_width)
    y = GROUND
    cv2.rectangle(frame, (x - w, y - 5), (x + w, y + 5), GOLD, -1)
    for edge in (x - w, x + w):
        cv2.line(frame, (edge, y), (edge, y - 18), GOLD, 3)
    cv2.line(frame, (x, y), (x, y - 78), WHITE, 2)
    cv2.fillConvexPoly(
        frame, np.int32([(x, y - 78), (x + 42, y - 65), (x, y - 54)]), GOLD, cv2.LINE_AA
    )
    text_centered(
        frame,
        f"+/- {g.half_width / cfg.SCALE_PX_PER_M:.2f} m",
        x,
        y + 34,
        0.52,
        GOLD,
        1,
    )


def flight(frame, g):
    plane = g.plane
    if plane is not None:
        if len(plane.trail) > 1:
            cv2.polylines(frame, [np.int32(plane.trail)], False, WHITE, 2, cv2.LINE_AA)
        if plane.flying:
            draw_plane(frame, plane.x, plane.y, plane.heading_deg(), 27)
        elif plane.outcome == physics.OUTCOME_GROUND:
            age = g.result_timer
            bounce = 14 * abs(math.sin(age * 12)) * math.exp(-5 * age)
            draw_plane(frame, plane.x, GROUND - 11 - bounce, -7, 27)
            if g.fx_enabled and age < 0.9:
                for i in range(20):
                    a = math.pi * i / 19
                    x = int(plane.x + math.cos(a) * age * 154)
                    y = int(GROUND - 8 - math.sin(a) * age * 320 + 305 * age * age)
                    if y < GROUND:
                        cv2.circle(
                            frame,
                            (x, y),
                            3,
                            (GOLD, MINT, WHITE)[i % 3] if g.last_throw.hit else DIM,
                            -1,
                        )
    elif g.plane_in_hand:
        c = g.controller
        if g.winding_up:
            arc = physics.predicted_arc(
                c.preview_power, c.preview_angle_deg, g.current_wind
            )
            for x, y in arc[::2]:
                cv2.circle(frame, (int(x), int(y)), 3, MINT, -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(np.int32(arc[-1])), 9, MINT, 2, cv2.LINE_AA)
        draw_plane(
            frame, physics.launch_x(), physics.launch_y(), c.preview_angle_deg, 34
        )


def menu(frame, g):
    draw_plane(frame, 888, 237, 16 + 3 * math.sin(g.clock * 2), 146)
    cv2.rectangle(frame, (54, 53), (634, 663), INK, -1)
    text(frame, "PAPER PLANE", (94, 154), 2.02, WHITE, 4)
    text(frame, "Land beside the flag. Aim for the centre.", (96, 204), 0.63, DIM, 1)
    text(frame, "DIFFICULTY", (96, 281), 0.55, MINT, 1)
    for i, label in enumerate(("Easy", "Normal", "Expert")):
        selected = g.level == label
        text(
            frame,
            f"{i + 1}  {label}",
            (96 + i * 167, 325),
            0.69,
            WHITE if selected else DIM,
            2 if selected else 1,
        )
        if selected:
            cv2.line(frame, (96 + i * 167, 340), (220 + i * 167, 340), MINT, 3)
    mode = "Practice / unlimited" if g.practice else "Challenge / 3 throws"
    text(frame, "T    " + mode, (96, 402), 0.73, WHITE)
    text(frame, "H    How to play", (96, 449), 0.73, WHITE)
    text(frame, "Personal best   " + str(g.record) + " / 300", (96, 503), 0.58, DIM, 1)
    cv2.rectangle(frame, (96, 535), (587, 597), MINT, -1)
    label = "K   PLAY WITH KEYBOARD" if g.camera_lost else "SPACE   START"
    text_centered(frame, label, 342, 575, 0.76, INK)
    text(frame, "X   Fullscreen       Q   Quit", (96, 633), 0.55, DIM, 1)
    if g.camera_lost:
        text(frame, "Camera offline     C   Retry", (725, 672), 0.78, GOLD)
    elif not g.demo:
        text(frame, "K   Switch to keyboard", (725, 672), 0.66, WHITE)


def tutorial(frame, g):
    cv2.rectangle(frame, (140, 84), (1140, 635), INK, -1)
    text(frame, "HOW TO PLAY", (207, 181), 1.42, WHITE, 3)
    steps = (
        (
            ("Set power", "A reduces power. D adds power."),
            ("Aim", "W raises the nose. S lowers it."),
            ("Launch", "Press SPACE to throw and again to continue."),
        )
        if g.demo
        else (
            ("Pinch", "Hold thumb and index finger together."),
            ("Wind up", "Move your hand left and down."),
            ("Throw", "Swing right and up. Open your fingers."),
        )
    )
    for i, (title, copy) in enumerate(steps):
        y = 266 + 84 * i
        text(frame, f"0{i + 1}   {title}", (210, y), 0.76, MINT)
        text(frame, copy, (485, y), 0.66, WHITE, 1)
    text(
        frame,
        "Land inside the gold strip. The centre is worth 100 points.",
        (210, 515),
        0.68,
        DIM,
        1,
    )
    text(frame, "SPACE   Continue        M   Menu", (210, 584), 0.74, GOLD)


def hud(frame, g):
    cv2.rectangle(frame, (0, 0), (1279, 87), INK, -1)
    status = "PRACTICE" if g.practice else f"THROW   {g.throw_number} / 3"
    text(frame, status, (32, 37), 0.72, WHITE)
    text(frame, g.level.upper(), (32, 68), 0.51, DIM, 1)
    if not g.practice:
        text(frame, f"{g.score} PTS", (271, 37), 0.72, MINT)
        text(frame, f"{g.hits} HITS", (271, 68), 0.51, DIM, 1)
    wind = g.current_wind
    name = "CALM" if abs(wind) < 1 else ("TAILWIND" if wind > 0 else "HEADWIND")
    text_right(frame, name, 1244, 37, 0.69, GOLD)
    text_right(frame, f"{wind:+.0f} px/s^2", 1244, 68, 0.55, WHITE, 1)
    if abs(wind) >= 1:
        dx = int(math.copysign(12 + abs(wind) * 0.54, wind))
        cv2.arrowedLine(
            frame, (970 - dx, 43), (970 + dx, 43), GOLD, 3, cv2.LINE_AA, tipLength=0.24
        )
    c = g.controller
    if g.state == GameState.PLAY:
        guide = {
            ControlState.IDLE: "Pinch to grip",
            ControlState.HOLD: "Pull left and down",
            ControlState.WINDUP: "Swing up and right, then release",
        }
        tip = (
            "A/D Power    W/S Angle    SPACE Throw"
            if g.demo
            else guide.get(c.state, "Ready")
        )
        text_centered(frame, c.active_message(g.clock) or tip, 654, 52, 0.59, WHITE, 1)
        if g.plane_in_hand:
            text(frame, f"POWER  {c.preview_power:.0%}", (42, 660), 0.58, WHITE)
            bar(frame, 209, 648, 207, 12, c.preview_power, MINT)
            text(
                frame, f"ANGLE  {c.preview_angle_deg:.0f} deg", (470, 660), 0.58, WHITE
            )
    text(
        frame,
        "M  Menu      H  Help      P  Pause      R  Restart      F  Effects      X  Fullscreen      Q  Quit",
        (42, 700),
        0.52,
        DIM,
        1,
    )


def result(frame, g):
    t = g.last_throw
    cv2.rectangle(frame, (70, 154), (593, 462), INK, -1)
    text(
        frame,
        ("HIT" if t.hit else "MISS") + f"    +{t.points} pts",
        (108, 227),
        1.22,
        MINT if t.hit else CORAL,
        3,
    )
    desc = (
        f"Error   {t.error_m:.2f} m"
        if t.outcome == physics.OUTCOME_GROUND
        else "No landing"
    )
    text(frame, desc, (110, 287), 0.8, WHITE)
    text(
        frame,
        f"Power {t.power:.0%}     Angle {t.angle_deg:.0f} deg",
        (110, 332),
        0.65,
        DIM,
        1,
    )
    prompt = (
        "SPACE   Results"
        if g.complete
        else ("SPACE   Next throw" if g.demo else "Pinch for next throw")
    )
    text(frame, prompt, (110, 412), 0.74, GOLD)


def final(frame, g):
    cv2.rectangle(frame, (173, 56), (1107, 657), INK, -1)
    text(frame, "FLIGHT REPORT", (236, 146), 1.32, WHITE, 3)
    text_right(frame, f"{g.score} / 300", 1040, 146, 1.12, MINT, 3)
    best = (
        "-"
        if not g.best_throw
        else f"#{g.best_throw.index}  {g.best_throw.error_m:.2f} m"
    )
    avg = "-" if g.average_error is None else f"{g.average_error:.2f} m"
    text(
        frame,
        f"Hits  {g.hits}/3      Average  {avg}      Best  {best}",
        (237, 213),
        0.69,
        WHITE,
        1,
    )
    for x, label in zip(
        (240, 439, 619, 790, 946), ("THROW", "WIND", "ERROR", "RESULT", "PTS")
    ):
        text(frame, label, (x, 289), 0.56, DIM, 1)
    for i, t in enumerate(g.throws):
        error = f"{t.error_m:.2f} m" if t.outcome == physics.OUTCOME_GROUND else "-"
        row = (
            str(t.index),
            f"{t.wind:+.0f}",
            error,
            "HIT" if t.hit else "MISS",
            str(t.points),
        )
        for x, value in zip((240, 439, 619, 790, 946), row):
            text(frame, value, (x, 345 + i * 55), 0.71, MINT if t.hit else CORAL)
    record = (
        "Could not save record"
        if g.save_failed
        else f"{g.level}    Personal best   {g.record} pts"
    )
    text(frame, record, (237, 534), 0.7, WHITE, 1)
    text(
        frame, "R   Play again        M   Menu        Q   Quit", (237, 605), 0.71, GOLD
    )


def draw_frame(game, camera_frame, hand, fx=None, pulse_value=0.5):
    frame = landscape().copy()
    if fx is not None:
        fx.draw(frame, game.current_wind)
    if game.tutorial:
        tutorial(frame, game)
    elif game.state == GameState.INTRO:
        menu(frame, game)
    elif game.state == GameState.FINAL:
        final(frame, game)
    else:
        goal(frame, game)
        flight(frame, game)
        hud(frame, game)
        if game.state == GameState.RESULT:
            result(frame, game)
        if camera_frame is not None and game.state != GameState.FLY:
            camera = camera_frame.copy()
            if hand is not None:
                draw_hand(camera, hand)
            frame[102:237, 1020:1260] = cv2.resize(camera, (240, 135))
        if game.hint and game.state != GameState.FLY:
            cv2.rectangle(frame, (310, 103), (970, 153), INK, -1)
            text_centered(frame, game.hint, 640, 136, 0.67, GOLD, 1)
        if game.paused:
            cv2.rectangle(frame, (395, 278), (885, 413), INK, -1)
            text_centered(frame, "PAUSED", 640, 342, 1.3, WHITE, 3)
            text_centered(frame, "P   Resume", 640, 390, 0.68, MINT)
    return frame
