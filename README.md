# Paper Plane — hand-gesture paper airplane throw

A 2D side-view party game: pinch a virtual paper plane with your hand, swing
your arm to wind up, and open your fingers to throw it into a landing zone
while compensating for a random wind that changes every throw.

**Для защиты** — [сценарий показа и эксперимент](DEMO.md).
Запуск без камеры — `python main.py --demo`.

## Quick start

From the repository on Linux, run `./play` with Python 3.12 installed. The first
run sets up missing dependencies in .venv. Use `./play --demo` for direct
keyboard play or `./play --demo --practice --level Easy --fullscreen`.
Press M for the menu, 1/2/3 for Easy/Normal/Expert, T to toggle unlimited
calm practice, H for instructions and X for fullscreen. If the camera fails,
C retries and K starts a new keyboard game. Press SPACE between keyboard throws.

The target half-width is 96/64/40 px and the wind limit is 40/80/100 px/s².
A hit scores round(100 − 50 × distance / half-width). A miss scores zero.
Only completed challenges update ~/.paperplane records, separated by level
and input method. Video playback and practice never update records.

Run `./play --selftest`, `.venv/bin/python -m unittest` and
`.venv/bin/python experiment.py` without a camera or display.
See [slides](Presentation.pdf) and [report](Report.pdf).

## 1. Purpose and goal

**Who / why.** This project is a small, fully offline computer-vision game
built with MediaPipe Hands, OpenCV and NumPy. It exists to demonstrate
landmark-based gesture control ("Level 3": geometry of several hand landmarks,
normalised to palm size) without any neural network beyond the standard
MediaPipe hand model and without network access.

**What the player does.** The player sits in front of a webcam and shows one
hand. They:

1. **Grip** the plane by pinching thumb tip and index tip together.
2. **Wind up** by pulling the gripping hand back and down.
3. **Release** by swinging the hand forward and up while opening the fingers.

The direction of the swing sets the launch angle, and the hand speed at release
sets the throw power. Every throw shows its result immediately.

**What result the player gets.** After three throws the game reports how many
landed in the zone (out of 3), the mean error and best throw among ground landings, and
the wind that applied to each throw.

## 2. Scenario and success rule (Normal, camera challenge)

- The game is a **2D side view** (deliberate — MediaPipe provides reliable 2D
  landmarks, not depth).
- The player gets **3 throws**. Each throw has its own random wind in
  `[-80, +80] px/s^2`, shown on the HUD as an arrow, a label
  (`TAILWIND`/`HEADWIND`/`CALM`) and a numeric value.
- The **landing zone** is centred at `0.75 * width` on the ground with a
  half-width of `0.05 * width` (0.64 m either side of the centre at 1280 px
  and 100 px/m).
- **Success rule:** a throw is a **HIT** when the plane touches the ground
  inside the zone, i.e. `error_m = |x_landing - centre_x| / 100` is at most
  `half-width / 100` metres. Otherwise it is a **MISS**. Leaving the frame
  before touching the ground is also a MISS (shown as `No landing`).

## 3. Controls

All control geometry is computed from MediaPipe Hands landmarks and normalised
by palm size so nothing depends on camera distance:

```
palm       = dist(p0, p12)               # hand scale in pixels
pinch      = dist(p4, p8) / palm         # dimensionless grip closure
norm point = (p - p0) / palm             # for every control point
```

- Swing coordinates use the wrist position and palm scale frozen at grip, so moving the entire hand counts as movement.
- **Grip** = pinch closed: `pinch < PINCH_CLOSED (0.30)` for 3 consecutive
  frames → the plane is drawn in the hand (`HOLD`).
- **Wind-up** = while gripping, pulling the hand **back/down** by at least
  `WINDUP_MIN_BACK (0.25)` palm units → `WINDUP`, a predicted trajectory arc
  appears.
- **Release** = while in `WINDUP`, opening the fingers (above the higher of 0.45 and median grip + 0.28) while the hand moves **forward/up** with speed ≥
  `RELEASE_MIN_SPEED (0.8)` palm units/s → one release event.
- **Angle** = swing direction: `aim_angle_deg = atan2(-vy, vx)` clamped to
  `[5, 60]` degrees above horizontal.
- **Power** = hand speed at release, mapped linearly from
  `RELEASE_MIN_SPEED..RELEASE_MAX_SPEED` to `0..1`; it selects the launch speed
  `v0 = lerp(600, 1500, power)` px/s.
- Velocity is the least-squares slope of index-tip positions over 0.10 s,
  retaining at least three samples for low frame rates.
- Opening the fingers too slowly shows `TOO SLOW`, cancels the wind-up and
  leaves the plane in the hand.
- Losing the hand for more than `WINDUP_TIMEOUT (0.30)` s during `WINDUP`
  cancels the wind-up and returns to `IDLE` (score is kept).
- After a release, gesture input is ignored for `THROW_COOLDOWN (0.50)` s.

### Landmark index diagram

```
            8   12   16   20          MediaPipe Hands: 21 landmarks
            |    |    |    |          0  wrist
       4    7   11   15   19          4  thumb tip   ┐ pinch = dist(4, 8) / palm
       \   / \  / \  / \  /           5  index MCP   ┘
        6 5   10   14   18            8  index tip   -> also velocity sample point
          \   |    |    |             12 palm scale reference (palm = dist(0, 12))
           \  9   13   17
            \ |   |   /
              0 (wrist)
```

```
   4 (thumb tip) ......... 8 (index tip)
               pinch
   0 (wrist) -------- 12  (palm = dist(0, 12), normalisation scale)
```

### Keyboard

| Key | Action |
| --- | --- |
| `q` / `ESC` | quit (releases camera, closes windows) |
| `p` | pause / resume |
| `r` | restart the game |
| `f` | toggle decorative effects |
| `SPACE` | start from INTRO; advance the last RESULT to FINAL |

## 4. How to run

Fedora blocks system-wide `pip` (PEP 668), so the project uses a local
virtualenv inside the project folder:

```bash
cd /home/lexus/Documents/IT/paperplane
source .venv/bin/activate
python main.py
```

Requirements: Python 3.12, `numpy<2`, `mediapipe==0.10.21`,
`opencv-contrib-python==4.11.0.86`, and a webcam. No network access is used at
runtime; the standard MediaPipe hand model shipped inside the package is the
only model used.

Flags:

| Flag | Meaning |
| --- | --- |
| `--demo` | keyboard only, A/D power, W/S angle, SPACE throw or advance, fixed winds |
| `--camera N` | webcam index (default `0`) |
| `--video PATH` | use a video file instead of the webcam (looped) |
| `--no-fx` | disable decorative sine effects (gameplay identical) |
| `--selftest` | run the synthetic, camera-less self-test and exit 0 on success |

The webcam preview is **mirrored horizontally** (selfie view, `MIRROR_CAMERA = True`
in `config.py`) so that moving your hand to the right on screen matches moving
it to the right in real life; the flip is applied before hand tracking, so the
skeleton overlay and the release direction (`vx > 0` = forward) stay aligned
with what you see. `--video` files are never mirrored.

`--selftest` does not open a camera or a window. It feeds synthetic landmark
sequences through the real `ThrowController` and real physics and covers:
(a) a perfect throw → HIT, (b) an off-angle throw → MISS, (c) a slow release →
`TOO SLOW` with no launch, (d) 5 lost frames during `WINDUP` (wind-up survives)
and hand loss during `FLY` (flight unaffected).

## 5. Tuning table

Every tunable lives in `config.py` with a comment explaining its meaning and
what happens when it is increased. The most important ones:

| Constant | Value | Meaning | Effect of increasing |
| --- | --- | --- | --- |
| `PINCH_CLOSED` | 0.30 | pinch below this counts as gripping | easier to grip, more accidental grips |
| `PINCH_OPEN` | 0.45 | pinch above this counts as open | must open fingers wider to release |
| `GRIP_FRAMES` | 3 | consecutive closed frames required to grip | steadier grip, slower to grip |
| `RELEASE_MIN_SPEED` | 0.8 | minimum hand speed for a valid release (palm units/s) | need a faster swing; slow swings show `TOO SLOW` |
| `RELEASE_MAX_SPEED` | 6.0 | speed that gives power 1.0 | harder to reach full power |
| `WINDUP_MIN_BACK` | 0.25 | back/down travel that enters `WINDUP` (palm units) | longer wind-up required |
| `WINDUP_TIMEOUT` | 0.30 | seconds a hand may be lost during `WINDUP` | tolerates longer tracking dropouts |
| `THROW_COOLDOWN` | 0.50 | seconds of ignored input after release | longer pause between throws |
| `EMA_POS_ALPHA` | 0.45 | landmark smoothing factor (0..1) | less lag, more jitter |
| `VELOCITY_WINDOW` | 0.10 | seconds of samples for the release velocity | smoother, slower-reacting velocity |
| `MIN_ANGLE_DEG` / `MAX_ANGLE_DEG` | 5 / 60 | aim angle clamp (degrees) | flatter minimum / steeper maximum |
| `GRAVITY_PX_S2` | 900 | gravity in px/s² | shorter, faster-falling throws |
| `DRAG_K` | 0.0012 | quadratic drag coefficient | throws slow down sooner |
| `LIFT_CL` | 0.30 | lift coefficient (`lift = Cl*|v|²*perp_unit(v)`) | more glide/float (see `LIFT_UNIT_SCALE`) |
| `LIFT_UNIT_SCALE` | 0.0015 | unit scale mapping `Cl` to pixel units | more lift, longer flights |
| `WIND_RANGE_PX_S2` | 80 | random wind range ±px/s² per throw | stronger wind to compensate for |
| `V0_MIN_PX_S` / `V0_MAX_PX_S` | 600 / 1500 | launch speed at power 0 / 1 | longer throws across the board |
| `PHYSICS_SUBSTEPS` | 3 | Euler substeps per fixed 1/60 s tick | more accurate, slightly more CPU |
| `SCALE_PX_PER_M` | 100 | HUD conversion 100 px = 1 m | every distance reads smaller |
| `THROWS_PER_GAME` | 3 | throws before FINAL | longer game |

## 6. Honest limitations

- **Side view only.** MediaPipe gives unreliable depth, so the game is a
  deliberate 2D side view; there is no true 3D throwing.
- **"Power" is image-space hand speed, not real force.** It is derived from
  normalised landmark motion, not from a physical measurement.
- **Thresholds depend on camera distance and lighting.** Palm-size
  normalisation removes the distance scale, but detection confidence and
  landmark jitter still vary with lighting, background and camera placement.
- **No Cyrillic in the HUD.** `cv2.putText` uses Hershey fonts that cannot
  render Cyrillic glyphs; all UI text is English ASCII.
- **Fast swings can briefly lose tracking.** MediaPipe may drop the hand for a
  few frames during a fast swing; `WINDUP_TIMEOUT` covers short dropouts.
- **Pip needs a virtualenv on Fedora** (PEP 668); the project ships with a
  `.venv` inside the project folder and nothing is installed system-wide.
- **Wayland / Qt.** The `opencv-python` pip wheel bundles Qt5 with only the
  `xcb` platform plugin. On a Wayland session `main.py` detects the missing
  Wayland plugin and falls back to `QT_QPA_PLATFORM=xcb` (XWayland).

## 7. Original development log (before the interface and gameplay update)

**Tasks given to the LLM.**

- Set up the project folder, virtualenv and dependencies (numpy<2,
  mediapipe 0.10.21, opencv-python 4.10.0.84), without `sudo` and without
  downloading models.
- Implement `config.py` (all tunables + ASCII `UI_STRINGS`), `hand_tracker.py`
  (MediaPipe Hands, palm normalisation, EMA), `control.py` (grip / wind-up /
  release state machine with cooldown and hand-loss rules), `physics.py`
  (Euler 2D flight with gravity, drag, lift, wind and a predicted-arc helper),
  `game.py` (INTRO / PLAY / FLY / RESULT / FINAL, 3 throws, scoring, restart),
  `render.py` (scene + HUD), `fx.py` (optional sine-based decorative effects)
  and `main.py` (CLI, main loop, selftest entry point).
- Provide `--selftest` with synthetic landmarks through the real controller and
  physics, covering HIT, MISS, TOO SLOW and hand loss.
- Write this README, add git config, `.gitignore`, `.gitattributes`, and make
  small Conventional Commits.

**How the result was verified.**

- `python main.py --selftest` exits `0` with HIT and MISS both achievable,
  case (c) rejected as `TOO SLOW` without launch, and case (d) passing
  (wind-up survives 5 lost frames; flight is identical with no hand).
- Every game state (INTRO, PLAY, FLY, RESULT, FINAL) was rendered headlessly
  to a 1280×720 BGR canvas without errors.
- A synthetic three-throw game run reached FINAL with hits, average error and
  best throw, and `restart()` reset to a fresh round.
- Keyboard handling (`q`, `ESC`, `p`, `r`, `f`, `SPACE`) was unit-checked.
- The interactive window was launched with `--no-fx` (and with a generated
  `--video` clip) on the X11/XWayland session: it ran until killed by timeout
  with no exceptions.
- Random-wind playability was checked: for 200 random winds the best
  achievable error was at most 0.045 m, well inside the ±0.64 m zone.
- Imports were audited: only the standard library, `cv2`, `numpy` and
  `mediapipe`.

### Git hook

The repository ships an optional `commit-msg` hook in `.githooks/` that
enforces Conventional Commits. It is enabled with
`git config core.hooksPath .githooks` and can be bypassed with
`git commit --no-verify`.
