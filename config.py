"""Central configuration for the Paper Plane hand-throw game.

Every tunable used by gameplay logic lives here with a comment explaining
what it means and what happens when it is increased.  All user-facing text
is English and strictly ASCII (OpenCV ``putText`` cannot render Cyrillic).
"""

# ==========================================================================
# Frame, timing and world scale
# ==========================================================================
FRAME_WIDTH = 1280          # Canvas width in pixels; the whole scene works in this frame.
FRAME_HEIGHT = 720          # Canvas height in pixels.
SCALE_PX_PER_M = 100.0      # HUD/score conversion: 100 px = 1 m (larger -> every distance reads smaller).
WINDOW_NAME = "Paper Plane - MediaPipe Hand Throw"
CAMERA_INDEX = 0            # Default webcam index passed to cv2.VideoCapture.
MIRROR_CAMERA = True        # Mirror the webcam frame horizontally (selfie view, like a mirror):
                            # screen motion then matches the player's real motion. True = mirrored,
                            # False = raw camera orientation.  --video files are never mirrored.
PREFERRED_FPS = 30.0        # Frame rate requested from the camera; also the synthetic selftest rate.
MIN_FRAME_DT = 1.0 / 120.0  # Lower clamp for a real frame delta in seconds (avoids huge velocities on hitches).
MAX_FRAME_DT = 1.0 / 15.0   # Upper clamp for a real frame delta in seconds (tabs/pauses do not jump the sim).
MAX_READ_FAILURES = 30      # Consecutive camera read failures tolerated before aborting the loop.
VIDEO_LOOP = True           # With --video: restart the file from frame 0 when it ends.

# ==========================================================================
# Scene layout (fractions of the frame; changing them moves scene objects)
# ==========================================================================
GROUND_Y_FRAC = 0.86        # Ground line height as a fraction of FRAME_HEIGHT (larger -> ground lower on screen).
LAUNCH_X_FRAC = 0.26        # Horizontal launch position of the plane (larger -> plane starts closer to target).
LAUNCH_Y_FRAC = 0.55        # Vertical launch position of the plane (larger -> plane starts lower, shorter flights).
LANDING_ZONE_CENTER_FRAC = 0.75   # Landing zone centre as a fraction of FRAME_WIDTH (larger -> target further right).
LANDING_ZONE_HALF_FRAC = 0.05     # Landing zone half-width as a fraction of FRAME_WIDTH (larger -> easier HIT).

# ==========================================================================
# Hand tracking and normalisation
# ==========================================================================
MAX_NUM_HANDS = 1               # Only one hand is tracked (the throwing hand).
MIN_DETECTION_CONFIDENCE = 0.6  # MediaPipe palm detection threshold (larger -> fewer false detections, more dropouts).
MIN_TRACKING_CONFIDENCE = 0.6   # MediaPipe landmark tracking threshold (larger -> steadier but easier to lose).
MIN_PALM_PX = 12.0              # Hands smaller than this (pixels) are rejected so division by palm size is safe.

# MediaPipe Hands landmark indices used by the controller.
WRIST_IDX = 0                   # Wrist, normalisation origin.
THUMB_TIP_IDX = 4               # Thumb tip, one side of the pinch.
INDEX_TIP_IDX = 8               # Index tip, other side of the pinch; also the velocity sample point.
PALM_END_IDX = 12               # Palm scale reference. NOTE: in MediaPipe index 12 is the middle
                                # finger TIP (index 9 is the middle MCP); the specified formula
                                # palm = dist(p0, p12) is used as-is.

# ==========================================================================
# Throw controller (grip -> wind-up -> release), palm-normalised units
# ==========================================================================
PINCH_CLOSED = 0.30             # pinch < this counts as closed (larger -> easier to grip).
PINCH_OPEN = 0.45               # pinch > this counts as open (larger -> must open fingers wider to release).
GRIP_FRAMES = 3                 # Consecutive closed-pinch frames needed to grip (larger -> steadier grip, slower).
RELEASE_MIN_SPEED = 0.8         # Minimum palm units/s for a valid release (larger -> must swing faster; slow = TOO SLOW).
RELEASE_MAX_SPEED = 6.0         # Speed mapped to full power 1.0 (larger -> harder to reach full power).
WINDUP_MIN_BACK = 0.25          # Back/down travel in palm units that enters WINDUP (larger -> longer wind-up).
WINDUP_TIMEOUT = 0.30           # Seconds a hand may be lost during WINDUP before the wind-up is cancelled.
THROW_COOLDOWN = 0.50           # Seconds of ignored gesture input after a release.
EMA_POS_ALPHA = 0.45            # EMA smoothing factor for landmarks, 0..1 (larger -> less lag, more jitter).
VELOCITY_WINDOW = 0.10          # Seconds of index-tip samples used for the release velocity estimate.
MIN_ANGLE_DEG = 5.0             # Lower clamp of the aim angle (larger -> flatter minimum throw).
MAX_ANGLE_DEG = 60.0            # Upper clamp of the aim angle (larger -> steeper maximum throw).
DEFAULT_AIM_ANGLE_DEG = 35.0    # Preview angle while winding up before any forward/up motion is seen.
WINDUP_PREVIEW_FULL = 0.75      # Back/down travel (palm units) that maps wind-up progress to preview power 1.0.
MESSAGE_TIME = 1.0              # Seconds a transient controller message (e.g. TOO SLOW) stays on screen.
BACK_DOWN_DIR = (-0.7071067811865476, 0.7071067811865476)  # Unit vector "back/down" in image coords (-x, +y).

# ==========================================================================
# Flight physics (all values in pixels and seconds; 100 px = 1 m)
# ==========================================================================
GRAVITY_PX_S2 = 900.0           # Downward acceleration in px/s^2 (larger -> shorter, faster-falling throws).
DRAG_K = 0.0012                 # Quadratic drag coefficient: a_drag = -k*|v|*v (larger -> throws die sooner).
LIFT_CL = 0.30                  # Dimensionless lift coefficient from the design brief: lift = Cl*|v|^2*perp_unit(v).
LIFT_UNIT_SCALE = 0.0015        # Unit scale applied to Cl*|v|^2 in pixel units.  Effective lift coefficient is
                                # LIFT_CL*LIFT_UNIT_SCALE = 0.00045 px^-1*s.  A raw Cl=0.30 at ~1000 px/s gives
                                # ~300000 px/s^2 (~330 g), which loops the plane backwards instantly, so the raw
                                # value is kept and scaled.  Larger -> more glide/float, longer flights.
WIND_RANGE_PX_S2 = 80.0         # Wind acceleration is uniform in [-WIND_RANGE, +WIND_RANGE] px/s^2 per throw
                                # (larger -> stronger random head/tail wind the player must compensate).
V0_MIN_PX_S = 600.0             # Launch speed at power 0.0 (larger -> even weak throws fly further).
V0_MAX_PX_S = 1500.0            # Launch speed at power 1.0 (larger -> full-power throws fly much further).
PHYSICS_SUBSTEPS = 3            # Euler substeps per fixed tick (larger -> more accurate, slightly more CPU).
MAX_FLIGHT_TIME = 6.0           # Safety cap on one flight in seconds (larger -> tolerates extreme flights).
PREVIEW_DT = 1.0 / 60.0         # Integration step used by the predicted-arc helper (seconds).
TRAIL_MAX_POINTS = 90           # Maximum number of points kept in the plane's flight trail.
THROWS_PER_GAME = 3             # Throws before the FINAL summary (larger -> longer game).
RESULT_TO_FINAL_DELAY = 1.6     # Seconds the last throw result stays before the FINAL panel (larger -> longer look).
WIND_CALM_THRESHOLD = 1.0       # |wind| below this (px/s^2) is labelled CALM on the HUD.

# ==========================================================================
# Optional procedural effects (fx.py) - decorative only, never gameplay
# ==========================================================================
FX_STREAK_COUNT = 18            # Number of wind streaks drawn in the sky.
FX_STREAK_MARGIN = 80.0         # Horizontal wrap margin in pixels for streaks.
FX_STREAK_Y_MIN_FRAC = 0.06     # Top of the streak band (fraction of FRAME_HEIGHT).
FX_STREAK_Y_MAX_FRAC = 0.74     # Bottom of the streak band (fraction of FRAME_HEIGHT).
FX_STREAK_LENGTH_MIN = 18.0     # Shortest streak in pixels.
FX_STREAK_LENGTH_MAX = 64.0     # Longest streak in pixels.
FX_STREAK_BASE_SPEED = 110.0    # Streak drift speed in px/s at calm wind.
FX_STREAK_WIND_GAIN = 0.9       # Extra drift speed in px/s per (px/s^2) of wind.
FX_STREAK_WOBBLE = 9.0          # Vertical sine wobble amplitude in pixels.
FX_STREAK_WOBBLE_OMEGA = 1.3    # Angular frequency of the first wobble harmonic (rad/s).
FX_STREAK_WOBBLE_OMEGA2 = 2.1   # Angular frequency of the second wobble harmonic (rad/s).
FX_STREAK_SECOND_HARMONIC = 0.5 # Weight of the second wobble sine (sine-sum shaping).
FX_STREAK_PHASE_MUL = 1.7       # Phase multiplier for the second wobble sine.
FX_CLOUD_COUNT = 6              # Number of procedural clouds.
FX_CLOUD_SPEED = 14.0           # Cloud drift speed in px/s (larger -> faster drifting clouds).
FX_CLOUD_WIND_GAIN = 0.25       # Extra cloud drift in px/s per (px/s^2) of wind.
FX_CLOUD_Y_MIN_FRAC = 0.05      # Top of the cloud band (fraction of FRAME_HEIGHT).
FX_CLOUD_Y_MAX_FRAC = 0.34      # Bottom of the cloud band (fraction of FRAME_HEIGHT).
FX_CLOUD_MIN_RADIUS = 22.0      # Smallest cloud radius in pixels.
FX_CLOUD_MAX_RADIUS = 46.0      # Largest cloud radius in pixels.
FX_CLOUD_BOB = 5.0              # Vertical sine bob amplitude of clouds in pixels.
FX_CLOUD_BOB_OMEGA = 0.5        # Angular frequency of the cloud bob (rad/s).
FX_PULSE_OMEGA = 6.0            # Angular frequency of the power-bar pulse (rad/s).
FX_PULSE_MIX = 0.25             # Weight of each sine in the power-bar pulse (sum stays in 0..1).
FX_PULSE_HARMONIC = 1.7         # Frequency multiplier of the second pulse sine.
FX_PULSE_PHASE = 0.6            # Phase offset (rad) of the second pulse sine.

# ==========================================================================
# Rendering style (BGR colours, as used by OpenCV)
# ==========================================================================
COLOR_BG = (28, 24, 20)             # Fallback background when no camera frame is available.
CAMERA_BG_ALPHA = 0.35              # Brightness factor of the dimmed camera feed behind the scene (0..1).
COLOR_GROUND = (38, 62, 44)         # Ground fill below the ground line.
COLOR_GROUND_LINE = (110, 170, 110) # Ground line colour.
COLOR_ZONE = (60, 220, 250)         # Landing zone marker colour.
COLOR_ZONE_FILL = (40, 120, 140)    # Landing zone highlight on the ground.
COLOR_THROWER = (200, 180, 140)     # Simple thrower marker at the launch point.
COLOR_PLANE = (245, 245, 245)       # Paper plane colour.
COLOR_TRAIL = (170, 210, 250)       # Flight trail colour.
COLOR_ARC = (120, 210, 255)         # Predicted trajectory arc colour.
COLOR_ARC_DOT = (90, 170, 230)      # Predicted landing marker colour.
COLOR_TEXT = (240, 240, 240)        # Primary HUD text.
COLOR_TEXT_DIM = (175, 175, 175)    # Secondary HUD text.
COLOR_ACCENT = (80, 220, 255)       # Highlighted HUD text / bars.
COLOR_OK = (90, 230, 130)           # Positive result (HIT, tailwind).
COLOR_BAD = (80, 80, 255)           # Negative result (MISS, TOO SLOW, headwind).
COLOR_WARN = (70, 190, 255)         # Warning / hint text.
COLOR_HAND = (0, 210, 255)          # Hand skeleton lines.
COLOR_HAND_POINT = (230, 230, 230)  # Hand landmark dots.
COLOR_PINCH_LINE = (90, 230, 130)   # Pinch line while gripping.
COLOR_PINCH_OPEN = (80, 80, 255)    # Pinch line while open.
COLOR_PANEL = (20, 20, 20)          # Overlay panel fill.
COLOR_FX_STREAK = (193, 186, 183)   # Wind streak colour.
COLOR_FX_CLOUD = (183, 166, 160)    # Cloud colour.
COLOR_BAR_BG = (60, 60, 60)         # Bar background.

FONT_SCALE_TITLE = 1.5              # Title font scale in render.
FONT_SCALE_LARGE = 1.1              # Large result font scale.
FONT_SCALE_MEDIUM = 0.7             # Panel body font scale.
FONT_SCALE_HUD = 0.62               # HUD text font scale.
FONT_SCALE_SMALL = 0.5              # Small helper text font scale.
THICKNESS_TEXT = 2                  # Default text stroke thickness.
THICKNESS_TEXT_THIN = 1             # Thin text stroke thickness.
THICKNESS_GROUND = 3                # Ground line thickness.
THICKNESS_ZONE = 9                  # Landing zone segment thickness.
THICKNESS_TRAIL = 2                 # Flight trail thickness.
THICKNESS_ARC = 2                   # Predicted arc thickness.
THICKNESS_HAND = 2                  # Hand skeleton thickness.
HAND_POINT_RADIUS = 4               # Radius of landmark dots in pixels.
PLANE_SIZE = 22                     # Half-size of the paper plane triangle in pixels.
MARGIN = 24                         # General screen margin in pixels.
PANEL_ALPHA = 0.72                  # Overlay panel opacity (0..1).
BANNER_ALPHA = 0.80                 # Banner overlay opacity (0..1).
BAR_WIDTH = 240                     # Power / wind-up bar width in pixels.
BAR_HEIGHT = 16                     # Power / wind-up bar height in pixels.
WIND_ARROW_MAX_LEN = 140.0          # Arrow length in pixels at full wind (|wind| = WIND_RANGE).
HUD_POWER_TEXT_Y = 0.80             # Vertical position of the power bar (fraction of FRAME_HEIGHT).
HUD_BAR_PAD = 8                     # Gap in pixels between HUD labels and bars.
PANEL_PAD = 26                      # Inner padding of overlay panels in pixels.
LINE_SPACING = 36                   # Vertical line spacing of panel text in pixels.
LINE_SPACING_LARGE = 50             # Vertical line spacing around large headline text in pixels.
RESULT_PANEL_W_FRAC = 0.52          # RESULT panel width as a fraction of FRAME_WIDTH.
RESULT_PANEL_H_FRAC = 0.44          # RESULT panel height as a fraction of FRAME_HEIGHT.
FINAL_PANEL_W_FRAC = 0.60           # FINAL panel width as a fraction of FRAME_WIDTH.
FINAL_PANEL_H_FRAC = 0.68           # FINAL panel height as a fraction of FRAME_HEIGHT.
INTRO_TITLE_Y_FRAC = 0.20           # Vertical position of the INTRO title (fraction of FRAME_HEIGHT).
WIND_ARROW_Y_FRAC = 0.17            # Vertical position of the wind arrow (fraction of FRAME_HEIGHT).
WIND_ARROW_MARGIN = 140             # Distance of the wind-arrow centre from the right edge in pixels.
HINT_Y_FRAC = 0.165                 # Vertical position of the centred state hint (fraction of FRAME_HEIGHT).
RESULT_NO_HAND_Y_FRAC = 0.72        # NO HAND banner y in RESULT (below the panel; fraction of FRAME_HEIGHT).
PLANE_IN_HAND_SCALE = 0.85          # Plane drawing scale while held in the hand.
ZONE_FLAG_HEIGHT = 64               # Height of the landing-zone flag pole in pixels.
ZONE_FLAG_WIDTH = 30                # Width of the landing-zone flag triangle in pixels.
ZONE_MARK_HEIGHT = 12               # Height of the landing-zone ground strip in pixels.
THROWER_HEAD_OFFSET = 132           # Head centre above ground in pixels.
THROWER_HEAD_RADIUS = 13            # Head radius in pixels.
THROWER_BODY_LENGTH = 68            # Torso length in pixels.
THROWER_LEG_SPREAD = 18             # Horizontal leg spread in pixels.
THROWER_ARM_LENGTH = 30             # Outstretched arm length in pixels.

# ==========================================================================
# User-facing text (English, ASCII only - cv2.putText cannot render Cyrillic)
# ==========================================================================
UI_STRINGS = {
    # Intro screen
    "title": "PAPER PLANE",
    "intro_goal": "Land the paper plane in the landing zone in 3 throws.",
    "intro_wind": "Watch the wind and compensate with angle and power.",
    "intro_hints": "GRIP  /  SWING  /  OPEN",
    "intro_grip": "GRIP  : pinch thumb + index finger together on the plane",
    "intro_swing": "SWING : pull the hand back and down while gripping",
    "intro_open": "OPEN  : swing forward and up, open fingers to release",
    "intro_start": "Press SPACE or grip the plane to start",
    "intro_hand": "Show one hand to the camera",
    # Hand / pause states
    "no_hand": "NO HAND - show your hand",
    "paused": "PAUSED - press P to resume",
    # Controller messages
    "too_slow": "TOO SLOW",
    "windup_cancelled": "WIND-UP CANCELLED",
    # HUD
    "throw_counter": "THROW {n}/{total}",
    "hits_counter": "HITS {hits}/{total}",
    "wind_label": "WIND",
    "wind_calm": "CALM",
    "wind_tail": "TAILWIND ->",
    "wind_head": "<- HEADWIND",
    "wind_value": "{wind:+.0f} px/s^2",
    "state_idle": "Pinch thumb + index finger to grip the plane",
    "state_grip": "GRIP: pull back/down to wind up",
    "state_windup": "OPEN fingers while swinging FORWARD/UP to release",
    "state_cooldown": "Get ready...",
    "state_result": "next: grip the plane again",
    "power_label": "POWER {pct:.0f}%",
    "angle_label": "ANGLE {deg:.0f} deg",
    "windup_label": "WIND-UP",
    "fx_label": "FX {state}",
    "fx_on": "ON",
    "fx_off": "OFF",
    "help": "Q/ESC quit   P pause   R restart   F fx",
    "zone_label": "LANDING ZONE  (+/- {half:.2f} m)",
    "thrower_label": "YOU",
    # Result screen
    "result_hit": "HIT",
    "result_miss": "MISS",
    "result_error": "ERROR {error:.2f} m",
    "result_wind": "WIND {wind:+.0f} px/s^2",
    "result_throw": "THROW {n}/{total}",
    "result_out": "LEFT THE FRAME",
    "result_last": "Press SPACE for the final summary",
    # Final screen
    "final_title": "FINAL RESULT",
    "final_hits": "HITS: {hits} / {total}",
    "final_avg": "AVERAGE ERROR: {avg:.2f} m",
    "final_best": "BEST THROW: {best}",
    "final_best_item": "throw {n} ({error:.2f} m)",
    "final_none": "-",
    "final_line": "throw {n}: {status:4s}  err {error:.2f} m  wind {wind:+.0f}",
    "final_restart": "Press R to restart",
    # Self-test output
    "selftest_header": "=== PAPER PLANE SELF-TEST (synthetic landmarks, no camera) ===",
    "selftest_case_a": "CASE (a) perfect throw -> expect HIT",
    "selftest_case_b": "CASE (b) off-angle throw -> expect MISS",
    "selftest_case_c": "CASE (c) slow release -> expect TOO SLOW, no launch",
    "selftest_case_d": "CASE (d) hand lost 5 frames in WINDUP, lost during FLY",
    "selftest_metrics": "  power={power} angle={angle} v0={v0} wind={wind} landing_x={landing} error_m={error} -> {status}",
    "selftest_rejected": "  rejected: {reason} (controller message: {message})",
    "selftest_no_launch": "  no launch: game_state={state} plane_launched={launched}",
    "selftest_windup_survives": "  windup survived {frames} lost frames: state={state} progress={progress:.2f}",
    "selftest_flight_survives": "  flight with no hand: outcome={outcome} landing_x={landing:.1f} throws_recorded={throws} game_state={state}",
    "selftest_summary": "SUMMARY: hit_achievable={hit} miss_achievable={miss} slow_rejected={slow} hand_loss_ok={loss}",
    "selftest_pass": "SELF-TEST PASSED (exit 0)",
    "selftest_fail": "SELF-TEST FAILED (exit 1)",
}
