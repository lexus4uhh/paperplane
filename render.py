"""Scene, hand, plane and HUD drawing (plain OpenCV primitives only).

All user-facing text comes from ``config.UI_STRINGS`` and is English ASCII,
because ``cv2.putText`` cannot render Cyrillic glyphs.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config as cfg
import physics
from control import ControlState
from game import Game, GameState, ThrowResult
from hand_tracker import HAND_CONNECTIONS, Hand

Point = Tuple[int, int]


# ==========================================================================
# Low-level helpers
# ==========================================================================
def fit_to_canvas(frame: np.ndarray, width: int = cfg.FRAME_WIDTH,
                  height: int = cfg.FRAME_HEIGHT) -> np.ndarray:
    """Letterbox a raw camera/video frame into the fixed game canvas size."""
    h, w = frame.shape[:2]
    scale = min(width / float(w), height / float(h))
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    off_x = (width - new_w) // 2
    off_y = (height - new_h) // 2
    canvas[off_y:off_y + new_h, off_x:off_x + new_w] = resized
    return canvas


def text(frame: np.ndarray, message: str, org: Point, scale: float, color,
         thickness: int = cfg.THICKNESS_TEXT) -> None:
    """Draw one line of ASCII text with the simple Hershey font."""
    cv2.putText(frame, message, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)


def text_size(message: str, scale: float,
              thickness: int = cfg.THICKNESS_TEXT) -> Tuple[int, int]:
    """Return (width, height) of a text string in pixels."""
    (w, h), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    return w, h


def text_centered(frame: np.ndarray, message: str, cx: int, y: int, scale: float,
                  color, thickness: int = cfg.THICKNESS_TEXT) -> None:
    """Draw text horizontally centred on cx with baseline at y."""
    w, _ = text_size(message, scale, thickness)
    text(frame, message, (int(cx - w / 2), int(y)), scale, color, thickness)


def text_right(frame: np.ndarray, message: str, right_x: int, y: int, scale: float,
               color, thickness: int = cfg.THICKNESS_TEXT) -> None:
    """Draw text right-aligned so its right edge is at right_x with baseline at y."""
    w, _ = text_size(message, scale, thickness)
    text(frame, message, (int(right_x - w), int(y)), scale, color, thickness)


def panel(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int,
          alpha: float = cfg.PANEL_ALPHA, color=cfg.COLOR_PANEL) -> None:
    """Draw a translucent filled rectangle with a thin border in place."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0.0, dst=frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), cfg.COLOR_TEXT_DIM, 1, cv2.LINE_AA)


def bar(frame: np.ndarray, x: int, y: int, w: int, h: int, frac: float, color) -> None:
    """Draw a horizontal meter: background plus a filled fraction (0..1)."""
    cv2.rectangle(frame, (x, y), (x + w, y + h), cfg.COLOR_BAR_BG, -1)
    filled = int(max(0.0, min(1.0, frac)) * w)
    if filled > 0:
        cv2.rectangle(frame, (x, y), (x + filled, y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), cfg.COLOR_TEXT_DIM, 1)


# ==========================================================================
# Background and static scene
# ==========================================================================
def _background(camera_frame: Optional[np.ndarray]) -> np.ndarray:
    """Return the canvas: a dimmed camera feed if available, else a flat fill."""
    if camera_frame is None:
        return np.full((cfg.FRAME_HEIGHT, cfg.FRAME_WIDTH, 3), cfg.COLOR_BG, dtype=np.uint8)
    return cv2.convertScaleAbs(camera_frame, alpha=cfg.CAMERA_BG_ALPHA, beta=0.0)


def _draw_ground(frame: np.ndarray) -> None:
    """Fill the ground band and draw the ground line."""
    gy = int(physics.ground_y())
    cv2.rectangle(frame, (0, gy), (cfg.FRAME_WIDTH, cfg.FRAME_HEIGHT), cfg.COLOR_GROUND, -1)
    cv2.line(frame, (0, gy), (cfg.FRAME_WIDTH, gy), cfg.COLOR_GROUND_LINE,
             cfg.THICKNESS_GROUND, cv2.LINE_AA)


def _draw_landing_zone(frame: np.ndarray) -> None:
    """Draw the landing zone strip, flag and its label."""
    gy = int(physics.ground_y())
    cx = int(physics.landing_zone_center())
    half = int(physics.landing_zone_half_width())
    cv2.line(frame, (cx - half, gy), (cx + half, gy), cfg.COLOR_ZONE,
             cfg.THICKNESS_ZONE, cv2.LINE_AA)
    cv2.rectangle(frame, (cx - half, gy), (cx + half, gy + cfg.ZONE_MARK_HEIGHT),
                  cfg.COLOR_ZONE_FILL, -1)

    pole_top = gy - cfg.ZONE_FLAG_HEIGHT
    cv2.line(frame, (cx, gy), (cx, pole_top), cfg.COLOR_TEXT_DIM, 2, cv2.LINE_AA)
    flag = np.array([[cx, pole_top], [cx + cfg.ZONE_FLAG_WIDTH, pole_top + 10],
                     [cx, pole_top + 22]], dtype=np.int32)
    cv2.fillPoly(frame, [flag], cfg.COLOR_ZONE, cv2.LINE_AA)

    label = cfg.UI_STRINGS["zone_label"].format(half=physics.landing_zone_half_width() / cfg.SCALE_PX_PER_M)
    text(frame, label, (cx - half, pole_top - 12), cfg.FONT_SCALE_SMALL, cfg.COLOR_ZONE,
         cfg.THICKNESS_TEXT_THIN)


def _draw_thrower(frame: np.ndarray) -> None:
    """Draw a minimal stick-figure thrower standing at the launch point."""
    x = int(physics.launch_x())
    gy = int(physics.ground_y())
    head_y = gy - cfg.THROWER_HEAD_OFFSET
    body_bottom = head_y + cfg.THROWER_HEAD_RADIUS + cfg.THROWER_BODY_LENGTH
    cv2.circle(frame, (x, head_y), cfg.THROWER_HEAD_RADIUS, cfg.COLOR_THROWER, 2, cv2.LINE_AA)
    cv2.line(frame, (x, head_y + cfg.THROWER_HEAD_RADIUS), (x, body_bottom),
             cfg.COLOR_THROWER, 3, cv2.LINE_AA)
    cv2.line(frame, (x, body_bottom), (x - cfg.THROWER_LEG_SPREAD, gy),
             cfg.COLOR_THROWER, 3, cv2.LINE_AA)
    cv2.line(frame, (x, body_bottom), (x + cfg.THROWER_LEG_SPREAD, gy),
             cfg.COLOR_THROWER, 3, cv2.LINE_AA)
    cv2.line(frame, (x, head_y + cfg.THROWER_HEAD_RADIUS + 18),
             (x + cfg.THROWER_ARM_LENGTH, head_y + cfg.THROWER_HEAD_RADIUS + 2),
             cfg.COLOR_THROWER, 3, cv2.LINE_AA)
    text(frame, cfg.UI_STRINGS["thrower_label"], (x - 18, gy + 22),
         cfg.FONT_SCALE_SMALL, cfg.COLOR_THROWER, cfg.THICKNESS_TEXT_THIN)


# ==========================================================================
# Hand, plane, trajectory
# ==========================================================================
def draw_hand(frame: np.ndarray, hand: Hand) -> None:
    """Draw the tracked hand skeleton, landmarks and pinch line."""
    pts = hand.raw_px
    for a, b in HAND_CONNECTIONS:
        p1 = (int(pts[a][0]), int(pts[a][1]))
        p2 = (int(pts[b][0]), int(pts[b][1]))
        cv2.line(frame, p1, p2, cfg.COLOR_HAND, cfg.THICKNESS_HAND, cv2.LINE_AA)
    for px, py in pts:
        cv2.circle(frame, (int(px), int(py)), cfg.HAND_POINT_RADIUS, cfg.COLOR_HAND_POINT, -1)
    p4 = pts[cfg.THUMB_TIP_IDX]
    p8 = pts[cfg.INDEX_TIP_IDX]
    pinch_color = cfg.COLOR_PINCH_LINE if hand.pinch < cfg.PINCH_CLOSED else cfg.COLOR_PINCH_OPEN
    cv2.line(frame, (int(p4[0]), int(p4[1])), (int(p8[0]), int(p8[1])),
             pinch_color, 2, cv2.LINE_AA)


def _plane_polygon(cx: float, cy: float, angle_deg: float, size: float) -> np.ndarray:
    """Return the three outer vertices of the paper plane (nose forward)."""
    # Local shape: nose at (+size, 0), two tail corners behind the centre.
    local = np.array([
        [size, 0.0],
        [-size * 0.70, -size * 0.55],
        [-size * 0.70, size * 0.55],
    ], dtype=float)
    return _rotate_translate(local, cx, cy, angle_deg)


def _rotate_translate(local: np.ndarray, cx: float, cy: float, angle_deg: float) -> np.ndarray:
    """Rotate local points by angle_deg above horizontal and translate to (cx, cy)."""
    theta = -math.radians(angle_deg)  # image y points down, so "up" is negative angle
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    pts = local @ rot.T
    pts[:, 0] += cx
    pts[:, 1] += cy
    return pts


def draw_plane(frame: np.ndarray, cx: float, cy: float, angle_deg: float,
               size: float = cfg.PLANE_SIZE) -> None:
    """Draw the paper plane (delta dart) at (cx, cy) heading angle_deg above horizontal."""
    poly = _plane_polygon(cx, cy, angle_deg, size)
    pts = np.round(poly).astype(np.int32)
    cv2.fillPoly(frame, [pts], cfg.COLOR_PLANE, cv2.LINE_AA)
    cv2.polylines(frame, [pts], True, (40, 40, 40), 1, cv2.LINE_AA)
    # Centre crease from the nose to the tail notch.
    notch = _rotate_translate(np.array([[-size * 0.70, 0.0]]), cx, cy, angle_deg)[0]
    nose = poly[0]
    cv2.line(frame, (int(nose[0]), int(nose[1])), (int(notch[0]), int(notch[1])),
             (40, 40, 40), 1, cv2.LINE_AA)


def _draw_trail(frame: np.ndarray, trail: List[Tuple[float, float]]) -> None:
    """Draw the flight trail polyline."""
    if len(trail) < 2:
        return
    pts = np.round(np.array(trail)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], False, cfg.COLOR_TRAIL, cfg.THICKNESS_TRAIL, cv2.LINE_AA)


def _draw_preview(frame: np.ndarray, game: Game) -> None:
    """Draw the predicted arc and landing marker while winding up."""
    ctrl = game.controller
    arc = physics.predicted_arc(ctrl.preview_power, ctrl.preview_angle_deg, game.current_wind)
    if len(arc) < 2:
        return
    pts = np.round(np.array(arc)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], False, cfg.COLOR_ARC, cfg.THICKNESS_ARC, cv2.LINE_AA)
    end_x, end_y = arc[-1]
    if 0 <= end_x <= cfg.FRAME_WIDTH:
        cv2.circle(frame, (int(end_x), int(min(end_y, physics.ground_y()))),
                   7, cfg.COLOR_ARC_DOT, 2, cv2.LINE_AA)


# ==========================================================================
# HUD widgets
# ==========================================================================
def _wind_widget(frame: np.ndarray, wind: float) -> None:
    """Draw the wind label, arrow and numeric value right-aligned in the top-right."""
    right = cfg.FRAME_WIDTH - cfg.MARGIN
    y_label = cfg.MARGIN + 18
    text_right(frame, cfg.UI_STRINGS["wind_label"], right, y_label,
               cfg.FONT_SCALE_HUD, cfg.COLOR_TEXT, cfg.THICKNESS_TEXT)

    if abs(wind) <= cfg.WIND_CALM_THRESHOLD:
        name, color = cfg.UI_STRINGS["wind_calm"], cfg.COLOR_TEXT_DIM
    elif wind > 0:
        name, color = cfg.UI_STRINGS["wind_tail"], cfg.COLOR_OK
    else:
        name, color = cfg.UI_STRINGS["wind_head"], cfg.COLOR_BAD
    value = cfg.UI_STRINGS["wind_value"].format(wind=wind)
    line = f"{name}  {value}" if name != cfg.UI_STRINGS["wind_calm"] else value
    text_right(frame, line, right, y_label + 28, cfg.FONT_SCALE_HUD, color,
               cfg.THICKNESS_TEXT_THIN)

    cx = int(cfg.FRAME_WIDTH - cfg.WIND_ARROW_MARGIN)
    cy = int(cfg.WIND_ARROW_Y_FRAC * cfg.FRAME_HEIGHT)
    length = int(abs(wind) / cfg.WIND_RANGE_PX_S2 * cfg.WIND_ARROW_MAX_LEN)
    if length < 4:
        cv2.circle(frame, (cx, cy), 5, cfg.COLOR_TEXT_DIM, 1, cv2.LINE_AA)
        return
    polarity = 1 if wind > 0 else -1
    start = (cx - polarity * length // 2, cy)
    end = (cx + polarity * length // 2, cy)
    cv2.arrowedLine(frame, start, end, color, 3, cv2.LINE_AA, tipLength=0.25)


def _power_widget(frame: np.ndarray, game: Game, fx_on: bool, pulse: float) -> None:
    """Draw power/angle/wind-up bars at the bottom centre while holding the plane."""
    ctrl = game.controller
    cx = cfg.FRAME_WIDTH // 2
    bar_x = cx - cfg.BAR_WIDTH // 2
    y = int(cfg.HUD_POWER_TEXT_Y * cfg.FRAME_HEIGHT)

    if ctrl.state == ControlState.WINDUP:
        power, angle = ctrl.preview_power, ctrl.preview_angle_deg
    else:
        power, angle = 0.0, cfg.DEFAULT_AIM_ANGLE_DEG

    label = cfg.UI_STRINGS["power_label"].format(pct=power * 100.0)
    text(frame, label, (bar_x, y - cfg.HUD_BAR_PAD), cfg.FONT_SCALE_HUD,
         cfg.COLOR_TEXT, cfg.THICKNESS_TEXT_THIN)
    bar_color = cfg.COLOR_ACCENT
    if fx_on:
        # Pulse modulates brightness only; the filled length is the real power.
        b, g, r = bar_color
        k = 0.65 + 0.35 * pulse
        bar_color = (int(b * k), int(g * k), int(r * k))
    bar(frame, bar_x, y, cfg.BAR_WIDTH, cfg.BAR_HEIGHT, power, bar_color)

    angle_txt = cfg.UI_STRINGS["angle_label"].format(deg=angle)
    text(frame, angle_txt, (bar_x + cfg.BAR_WIDTH + cfg.HUD_BAR_PAD, y + cfg.BAR_HEIGHT - 2),
         cfg.FONT_SCALE_HUD, cfg.COLOR_TEXT, cfg.THICKNESS_TEXT_THIN)

    windup_y = y + cfg.BAR_HEIGHT + cfg.HUD_BAR_PAD
    frac = ctrl.windup_progress / cfg.WINDUP_PREVIEW_FULL
    text(frame, cfg.UI_STRINGS["windup_label"], (bar_x - 84, windup_y + 11),
         cfg.FONT_SCALE_SMALL, cfg.COLOR_TEXT_DIM, cfg.THICKNESS_TEXT_THIN)
    bar(frame, bar_x, windup_y, cfg.BAR_WIDTH, 8, frac, cfg.COLOR_WARN)


def _state_hint(game: Game) -> str:
    """Return the contextual control hint for the current controller state."""
    state = game.controller.state
    if game.state == GameState.RESULT:
        return cfg.UI_STRINGS["state_result"]
    if game.state == GameState.PLAY:
        if state == ControlState.HOLD:
            return cfg.UI_STRINGS["state_grip"]
        if state == ControlState.WINDUP:
            return cfg.UI_STRINGS["state_windup"]
        if state == ControlState.COOLDOWN:
            return cfg.UI_STRINGS["state_cooldown"]
        if state == ControlState.IDLE:
            return cfg.UI_STRINGS["state_idle"]
    return ""


def _draw_hud(frame: np.ndarray, game: Game, fx_on: bool, pulse: float) -> None:
    """Draw counters, wind widget, state hints, transient messages and footer."""
    left = cfg.MARGIN
    top = cfg.MARGIN + 22
    total = cfg.THROWS_PER_GAME

    throw_txt = cfg.UI_STRINGS["throw_counter"].format(n=game.throw_number, total=total)
    hits_txt = cfg.UI_STRINGS["hits_counter"].format(hits=game.hits, total=total)
    text(frame, throw_txt, (left, top), cfg.FONT_SCALE_HUD, cfg.COLOR_TEXT, cfg.THICKNESS_TEXT)
    text(frame, hits_txt, (left, top + 28), cfg.FONT_SCALE_HUD, cfg.COLOR_ACCENT, cfg.THICKNESS_TEXT)

    _wind_widget(frame, game.current_wind)

    hint = _state_hint(game)
    if hint and game.state == GameState.PLAY:
        text_centered(frame, hint, cfg.FRAME_WIDTH // 2,
                      int(cfg.HINT_Y_FRAC * cfg.FRAME_HEIGHT),
                      cfg.FONT_SCALE_HUD, cfg.COLOR_WARN, cfg.THICKNESS_TEXT_THIN)

    if game.plane_in_hand:
        _power_widget(frame, game, fx_on, pulse)

    message = game.controller.active_message(game.clock)
    if message:
        text_centered(frame, message, cfg.FRAME_WIDTH // 2, int(cfg.FRAME_HEIGHT * 0.70),
                      cfg.FONT_SCALE_LARGE, cfg.COLOR_BAD, cfg.THICKNESS_TEXT)

    footer = cfg.UI_STRINGS["help"]
    text(frame, footer, (left, cfg.FRAME_HEIGHT - 18), cfg.FONT_SCALE_SMALL,
         cfg.COLOR_TEXT_DIM, cfg.THICKNESS_TEXT_THIN)
    fx_txt = cfg.UI_STRINGS["fx_label"].format(
        state=cfg.UI_STRINGS["fx_on"] if fx_on else cfg.UI_STRINGS["fx_off"])
    w, _ = text_size(fx_txt, cfg.FONT_SCALE_SMALL, cfg.THICKNESS_TEXT_THIN)
    text(frame, fx_txt, (cfg.FRAME_WIDTH - cfg.MARGIN - w, cfg.FRAME_HEIGHT - 18),
         cfg.FONT_SCALE_SMALL, cfg.COLOR_TEXT_DIM, cfg.THICKNESS_TEXT_THIN)


def _no_hand_banner(frame: np.ndarray, game: Game) -> None:
    """Show the NO HAND hint when a hand is expected but absent."""
    if game.state == GameState.FLY:
        # Flight continues without the hand; only a small reminder is shown.
        text_centered(frame, cfg.UI_STRINGS["no_hand"], cfg.FRAME_WIDTH // 2,
                      int(cfg.HINT_Y_FRAC * cfg.FRAME_HEIGHT),
                      cfg.FONT_SCALE_HUD, cfg.COLOR_WARN, cfg.THICKNESS_TEXT_THIN)
        return
    if game.state == GameState.RESULT:
        # Keep the RESULT panel readable: put the banner below it.
        y = int(cfg.RESULT_NO_HAND_Y_FRAC * cfg.FRAME_HEIGHT)
    else:
        y = int(cfg.FRAME_HEIGHT * 0.46)
    text_centered(frame, cfg.UI_STRINGS["no_hand"], cfg.FRAME_WIDTH // 2, y,
                  cfg.FONT_SCALE_LARGE, cfg.COLOR_WARN, cfg.THICKNESS_TEXT)


# ==========================================================================
# Overlays
# ==========================================================================
def _overlay_intro(frame: np.ndarray) -> None:
    """Draw the INTRO panel: title, goal, hints."""
    w = int(cfg.FRAME_WIDTH * 0.66)
    h = int(cfg.FRAME_HEIGHT * 0.66)
    x1 = (cfg.FRAME_WIDTH - w) // 2
    y1 = (cfg.FRAME_HEIGHT - h) // 2
    x2, y2 = x1 + w, y1 + h
    panel(frame, x1, y1, x2, y2)
    cx = cfg.FRAME_WIDTH // 2
    y = int(cfg.INTRO_TITLE_Y_FRAC * cfg.FRAME_HEIGHT)

    text_centered(frame, cfg.UI_STRINGS["title"], cx, y, cfg.FONT_SCALE_TITLE,
                  cfg.COLOR_ACCENT, 3)
    y += cfg.LINE_SPACING_LARGE
    for key, color in (("intro_goal", cfg.COLOR_TEXT), ("intro_wind", cfg.COLOR_TEXT),
                       ("intro_hints", cfg.COLOR_ACCENT), ("intro_grip", cfg.COLOR_TEXT_DIM),
                       ("intro_swing", cfg.COLOR_TEXT_DIM), ("intro_open", cfg.COLOR_TEXT_DIM)):
        text_centered(frame, cfg.UI_STRINGS[key], cx, y, cfg.FONT_SCALE_MEDIUM, color,
                      cfg.THICKNESS_TEXT_THIN)
        y += cfg.LINE_SPACING
    y += cfg.LINE_SPACING // 2
    text_centered(frame, cfg.UI_STRINGS["intro_start"], cx, y, cfg.FONT_SCALE_MEDIUM,
                  cfg.COLOR_OK, cfg.THICKNESS_TEXT_THIN)
    y += cfg.LINE_SPACING - 4
    text_centered(frame, cfg.UI_STRINGS["intro_hand"], cx, y, cfg.FONT_SCALE_SMALL,
                  cfg.COLOR_TEXT_DIM, cfg.THICKNESS_TEXT_THIN)


def _overlay_result(frame: np.ndarray, game: Game) -> None:
    """Draw the RESULT panel: HIT/MISS, error, wind, next prompt."""
    result = game.last_throw
    if result is None:
        return
    w = int(cfg.FRAME_WIDTH * cfg.RESULT_PANEL_W_FRAC)
    h = int(cfg.FRAME_HEIGHT * cfg.RESULT_PANEL_H_FRAC)
    x1 = (cfg.FRAME_WIDTH - w) // 2
    y1 = int(cfg.FRAME_HEIGHT * 0.14)
    x2, y2 = x1 + w, y1 + h
    panel(frame, x1, y1, x2, y2)
    cx = cfg.FRAME_WIDTH // 2
    y = y1 + cfg.PANEL_PAD + 24

    text_centered(frame, cfg.UI_STRINGS["result_throw"].format(n=result.index, total=cfg.THROWS_PER_GAME),
                  cx, y, cfg.FONT_SCALE_MEDIUM, cfg.COLOR_TEXT_DIM, cfg.THICKNESS_TEXT_THIN)
    y += cfg.LINE_SPACING_LARGE
    status = cfg.UI_STRINGS["result_hit"] if result.hit else cfg.UI_STRINGS["result_miss"]
    color = cfg.COLOR_OK if result.hit else cfg.COLOR_BAD
    text_centered(frame, status, cx, y, cfg.FONT_SCALE_TITLE, color, 3)
    y += cfg.LINE_SPACING_LARGE
    if result.outcome == physics.OUTCOME_OUT:
        text_centered(frame, cfg.UI_STRINGS["result_out"], cx, y, cfg.FONT_SCALE_MEDIUM,
                      cfg.COLOR_TEXT_DIM, cfg.THICKNESS_TEXT_THIN)
        y += cfg.LINE_SPACING - 6
    text_centered(frame, cfg.UI_STRINGS["result_error"].format(error=result.error_m),
                  cx, y, cfg.FONT_SCALE_LARGE, cfg.COLOR_TEXT, cfg.THICKNESS_TEXT)
    y += cfg.LINE_SPACING
    text_centered(frame, cfg.UI_STRINGS["result_wind"].format(wind=result.wind),
                  cx, y, cfg.FONT_SCALE_HUD, cfg.COLOR_TEXT_DIM, cfg.THICKNESS_TEXT_THIN)
    y += cfg.LINE_SPACING
    last_round = result.index >= cfg.THROWS_PER_GAME
    prompt = cfg.UI_STRINGS["result_last"] if last_round else cfg.UI_STRINGS["state_result"]
    text_centered(frame, prompt, cx, y, cfg.FONT_SCALE_HUD, cfg.COLOR_WARN,
                  cfg.THICKNESS_TEXT_THIN)


def _overlay_final(frame: np.ndarray, game: Game) -> None:
    """Draw the FINAL panel: hits, average error, best throw, per-throw wind."""
    w = int(cfg.FRAME_WIDTH * cfg.FINAL_PANEL_W_FRAC)
    h = int(cfg.FRAME_HEIGHT * cfg.FINAL_PANEL_H_FRAC)
    x1 = (cfg.FRAME_WIDTH - w) // 2
    y1 = (cfg.FRAME_HEIGHT - h) // 2
    x2, y2 = x1 + w, y1 + h
    panel(frame, x1, y1, x2, y2)
    cx = cfg.FRAME_WIDTH // 2
    y = y1 + cfg.PANEL_PAD + 20

    text_centered(frame, cfg.UI_STRINGS["final_title"], cx, y, cfg.FONT_SCALE_TITLE,
                  cfg.COLOR_ACCENT, 3)
    y += cfg.LINE_SPACING_LARGE

    best = game.best_throw
    best_txt = cfg.UI_STRINGS["final_none"]
    if best is not None:
        best_txt = cfg.UI_STRINGS["final_best_item"].format(n=best.index, error=best.error_m)
    lines = [
        (cfg.UI_STRINGS["final_hits"].format(hits=game.hits, total=cfg.THROWS_PER_GAME), cfg.COLOR_TEXT),
        (cfg.UI_STRINGS["final_avg"].format(avg=game.average_error), cfg.COLOR_TEXT),
        (cfg.UI_STRINGS["final_best"].format(best=best_txt), cfg.COLOR_TEXT),
    ]
    for line, color in lines:
        text_centered(frame, line, cx, y, cfg.FONT_SCALE_LARGE, color, cfg.THICKNESS_TEXT)
        y += cfg.LINE_SPACING
    y += 6
    for result in game.throws:
        status = cfg.UI_STRINGS["result_hit"] if result.hit else cfg.UI_STRINGS["result_miss"]
        line = cfg.UI_STRINGS["final_line"].format(
            n=result.index, status=status, error=result.error_m, wind=result.wind)
        color = cfg.COLOR_OK if result.hit else cfg.COLOR_BAD
        text_centered(frame, line, cx, y, cfg.FONT_SCALE_HUD, color, cfg.THICKNESS_TEXT_THIN)
        y += cfg.LINE_SPACING - 6
    y += 10
    text_centered(frame, cfg.UI_STRINGS["final_restart"], cx, y, cfg.FONT_SCALE_LARGE,
                  cfg.COLOR_OK, cfg.THICKNESS_TEXT)


def _overlay_paused(frame: np.ndarray) -> None:
    """Draw the paused banner over everything."""
    w, h = 560, 90
    x1 = (cfg.FRAME_WIDTH - w) // 2
    y1 = (cfg.FRAME_HEIGHT - h) // 2
    panel(frame, x1, y1, x1 + w, y1 + h, cfg.BANNER_ALPHA)
    text_centered(frame, cfg.UI_STRINGS["paused"], cfg.FRAME_WIDTH // 2,
                  y1 + h // 2 + 10, cfg.FONT_SCALE_LARGE, cfg.COLOR_WARN, cfg.THICKNESS_TEXT)


# ==========================================================================
# Public entry point
# ==========================================================================
def draw_frame(game: Game, camera_frame: Optional[np.ndarray], hand: Optional[Hand],
               fx=None, pulse_value: float = 0.5) -> np.ndarray:
    """Render one complete frame (scene, hand, plane, HUD and overlays).

    Args:
        game: current Game state.
        camera_frame: canvas-sized BGR frame from the camera/video, or None.
        hand: current smoothed Hand (for drawing), or None.
        fx: optional Fx instance; None means effects are disabled.
        pulse_value: 0..1 pulse factor from fx.pulse() for the power bar.

    Returns:
        The rendered BGR canvas.
    """
    frame = _background(camera_frame)
    _draw_ground(frame)
    _draw_landing_zone(frame)
    _draw_thrower(frame)

    if fx is not None:
        fx.draw(frame, game.current_wind)

    if hand is not None and not game.paused:
        draw_hand(frame, hand)

    _draw_plane_and_arc(frame, game)
    _draw_hud(frame, game, fx_on=fx is not None, pulse=pulse_value)

    if game.state == GameState.INTRO:
        _overlay_intro(frame)
    elif game.state == GameState.RESULT:
        _overlay_result(frame, game)
    elif game.state == GameState.FINAL:
        _overlay_final(frame, game)

    if not game.hand_present and not game.paused and (game.needs_hand or game.state == GameState.FLY):
        _no_hand_banner(frame, game)
    if game.paused:
        _overlay_paused(frame)

    return frame


def _draw_plane_and_arc(frame: np.ndarray, game: Game) -> None:
    """Draw the plane in the hand, the flight, the trail and the preview arc."""
    plane = game.plane
    if plane is not None:
        _draw_trail(frame, plane.trail)
    if game.state == GameState.FLY and plane is not None and plane.flying:
        draw_plane(frame, plane.x, plane.y, plane.heading_deg())
    elif game.state == GameState.RESULT and plane is not None:
        draw_plane(frame, plane.x, min(plane.y, physics.ground_y()), plane.heading_deg())
    elif game.plane_in_hand:
        _draw_plane_in_hand(frame, game)
    if game.winding_up:
        _draw_preview(frame, game)


def _draw_plane_in_hand(frame: np.ndarray, game: Game) -> None:
    """Draw the plane at the hand's pinch point, tilted to the preview heading."""
    ctrl = game.controller
    hand = game.hand
    angle = ctrl.preview_angle_deg if ctrl.state == ControlState.WINDUP else cfg.DEFAULT_AIM_ANGLE_DEG
    if hand is not None:
        pts = hand.raw_px
        pinch = (pts[cfg.THUMB_TIP_IDX] + pts[cfg.INDEX_TIP_IDX]) * 0.5
        cx, cy = float(pinch[0]), float(pinch[1])
    else:
        cx, cy = physics.launch_x(), physics.launch_y()
    draw_plane(frame, cx, cy, angle, cfg.PLANE_SIZE * cfg.PLANE_IN_HAND_SCALE)
