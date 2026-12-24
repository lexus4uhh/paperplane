"""2D side-view flight physics for the paper plane.

Physics model (Euler integration with ``PHYSICS_SUBSTEPS`` substeps per frame):

    a = (0, g) - k*|v|*v + Cl_eff*|v|^2 * perp_up(v) + (wind_x, 0)

* gravity  : ``(0, GRAVITY_PX_S2)``, +y points down in image coordinates.
* drag     : ``-k*|v|*v`` (quadratic drag opposing velocity).
* lift     : ``Cl*|v|^2*perp_unit(v)`` where ``perp_unit(v) = (vy, -vx)/|v|``
             (perpendicular to the velocity, pointing up for a rightward
             flight).  ``LIFT_UNIT_SCALE`` maps the dimensionless ``Cl`` to
             pixel units; see config.py for why it exists.
* wind     : constant horizontal acceleration ``(wind_x, 0)`` px/s^2.

All distances are pixels; ``SCALE_PX_PER_M`` converts to metres for the HUD.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import config as cfg

# Outcome tags returned by step()/simulate().
OUTCOME_FLYING = "flying"
OUTCOME_GROUND = "ground"
OUTCOME_OUT = "out"
OUTCOME_TIMEOUT = "timeout"


def ground_y() -> float:
    """Return the ground line y coordinate in pixels."""
    return cfg.GROUND_Y_FRAC * cfg.FRAME_HEIGHT


def launch_x() -> float:
    """Return the plane launch x coordinate in pixels."""
    return cfg.LAUNCH_X_FRAC * cfg.FRAME_WIDTH


def launch_y() -> float:
    """Return the plane launch y coordinate in pixels."""
    return cfg.LAUNCH_Y_FRAC * cfg.FRAME_HEIGHT


def landing_zone_center() -> float:
    """Return the landing zone centre x coordinate in pixels."""
    return cfg.LANDING_ZONE_CENTER_FRAC * cfg.FRAME_WIDTH


def landing_zone_half_width() -> float:
    """Return the landing zone half-width in pixels."""
    return cfg.LANDING_ZONE_HALF_FRAC * cfg.FRAME_WIDTH


def power_to_v0(power: float) -> float:
    """Linearly map release power (0..1) to launch speed v0 in px/s."""
    p = max(0.0, min(1.0, power))
    return cfg.V0_MIN_PX_S + (cfg.V0_MAX_PX_S - cfg.V0_MIN_PX_S) * p


def landing_error_m(x_landing: float) -> float:
    """Return absolute distance from the landing zone centre in metres."""
    return abs(x_landing - landing_zone_center()) / cfg.SCALE_PX_PER_M


def is_hit(x_landing: float) -> bool:
    """Return True when a landing x lies inside the landing zone (HIT)."""
    return landing_error_m(x_landing) <= landing_zone_half_width() / cfg.SCALE_PX_PER_M


def _acceleration(vx: float, vy: float, wind_x: float) -> tuple[float, float]:
    """Return (ax, ay) acceleration in px/s^2 for the current velocity and wind."""
    speed = math.hypot(vx, vy)
    # Quadratic drag: -k * |v| * v  (opposes motion).
    ax = -cfg.DRAG_K * speed * vx + wind_x
    ay = cfg.GRAVITY_PX_S2 - cfg.DRAG_K * speed * vy
    if speed > 1e-9:
        # Unit vector perpendicular to velocity, pointing "up" for rightward flight:
        # perp_unit = (vy, -vx) / |v|.  Multiplying by Cl_eff*|v|^2 gives
        # lift = Cl_eff*|v| * (vy, -vx).
        lift_coeff = cfg.LIFT_CL * cfg.LIFT_UNIT_SCALE * speed
        ax += lift_coeff * vy
        ay -= lift_coeff * vx
    return ax, ay


def _euler_substep(state: list[float], dt: float, wind_x: float) -> None:
    """Advance [x, y, vx, vy] in place by one explicit Euler substep."""
    x, y, vx, vy = state
    ax, ay = _acceleration(vx, vy, wind_x)
    vx += ax * dt
    vy += ay * dt
    x += vx * dt
    y += vy * dt
    state[0], state[1], state[2], state[3] = x, y, vx, vy


def _check_outcome(x: float, y: float, vy: float) -> str:
    """Classify a position as flying / ground / out of the frame."""
    if y >= ground_y() and vy > 0.0:
        return OUTCOME_GROUND
    if x < 0.0 or x > cfg.FRAME_WIDTH or y < 0.0:
        return OUTCOME_OUT
    return OUTCOME_FLYING


@dataclass
class Plane:
    """The thrown paper plane, integrated in 2D side view."""

    x: float
    y: float
    vx: float
    vy: float
    wind_x: float = 0.0
    elapsed: float = 0.0
    outcome: str = OUTCOME_FLYING
    trail: list[tuple[float, float]] = field(default_factory=list)

    remainder: float = 0.0

    @classmethod
    def launched(cls, power: float, aim_angle_deg: float, wind_x: float,
                 x: float | None = None, y: float | None = None) -> Plane:
        """Create a plane launched with the given power, angle and wind."""
        v0 = power_to_v0(power)
        angle_rad = math.radians(aim_angle_deg)
        vx = v0 * math.cos(angle_rad)          # forward (to the right)
        vy = -v0 * math.sin(angle_rad)         # up is negative y in image coords
        sx = launch_x() if x is None else x
        sy = launch_y() if y is None else y
        return cls(x=sx, y=sy, vx=vx, vy=vy, wind_x=wind_x, trail=[(sx, sy)])

    def clone(self) -> Plane:
        """Return an independent copy of the plane (used for previews)."""
        return Plane(self.x, self.y, self.vx, self.vy, self.wind_x,
                     self.elapsed, self.outcome, list(self.trail), self.remainder)

    @property
    def flying(self) -> bool:
        """True while the plane has not ended its flight."""
        return self.outcome == OUTCOME_FLYING

    @property
    def speed(self) -> float:
        """Current speed |v| in px/s."""
        return math.hypot(self.vx, self.vy)

    def heading_deg(self) -> float:
        """Direction of travel above the horizontal in degrees (for drawing)."""
        return math.degrees(math.atan2(-self.vy, self.vx))

    def step(self, dt: float, wind_x: float | None = None) -> str:
        """Advance the flight by dt seconds, integrating in substeps.

        Returns the outcome tag: 'flying', 'ground', 'out' or 'timeout'.
        The plane stops moving once its flight has ended.
        """
        if not self.flying:
            return self.outcome
        wind = self.wind_x if wind_x is None else wind_x
        self.wind_x = wind
        # Keep the numerical step identical for prediction and live playback.
        self.remainder += max(0.0, dt)
        while self.flying and self.remainder + 1e-12 >= cfg.PREVIEW_DT:
            self.remainder -= cfg.PREVIEW_DT
            self._tick(wind)
        return self.outcome

    def _tick(self, wind: float) -> None:
        sub_dt = cfg.PREVIEW_DT / cfg.PHYSICS_SUBSTEPS
        state = [self.x, self.y, self.vx, self.vy]
        for _ in range(cfg.PHYSICS_SUBSTEPS):
            _euler_substep(state, sub_dt, wind)
            self.elapsed += sub_dt
            outcome = _check_outcome(state[0], state[1], state[3])
            if outcome != OUTCOME_FLYING:
                self.outcome = outcome
                break
            if self.elapsed >= cfg.MAX_FLIGHT_TIME:
                self.outcome = OUTCOME_TIMEOUT
                break
        self.x, self.y, self.vx, self.vy = state
        self.trail.append((self.x, self.y))
        if len(self.trail) > cfg.TRAIL_MAX_POINTS:
            del self.trail[0]


def simulate_flight(power: float, aim_angle_deg: float, wind_x: float,
                    max_time: float | None = None) -> Plane:
    """Run a full standalone flight with the same physics and return the plane.

    Used by the predicted-arc helper and by the self-test.  Integration stops
    when the plane lands, leaves the frame, times out or reaches ``max_time``.
    """
    plane = Plane.launched(power, aim_angle_deg, wind_x)
    limit = cfg.MAX_FLIGHT_TIME if max_time is None else max_time
    dt = cfg.PREVIEW_DT
    while plane.flying and plane.elapsed < limit:
        plane.step(dt)
    return plane


def predicted_arc(power: float, aim_angle_deg: float, wind_x: float,
                  max_time: float | None = None) -> list[tuple[float, float]]:
    """Return the polyline of the predicted trajectory for the WINDUP preview."""
    limit = cfg.MAX_FLIGHT_TIME if max_time is None else max_time
    plane = Plane.launched(power, aim_angle_deg, wind_x)
    arc = [(plane.x, plane.y)]
    while plane.flying and plane.elapsed < limit:
        plane.step(cfg.PREVIEW_DT)
        arc.append((plane.x, plane.y))
    return arc


def make_wind(rng) -> float:
    """Draw a random per-throw wind acceleration in [-WIND_RANGE, +WIND_RANGE]."""
    return float(rng.uniform(-cfg.WIND_RANGE_PX_S2, cfg.WIND_RANGE_PX_S2))
