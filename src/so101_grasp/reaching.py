"""Reconstruct the pitch-only approach that preceded visual alignment on the bench."""

from math import ceil, cos, dist, isfinite, pi, sin

from . import JOINTS
from .grounding import pixel_box

# Maximum per-joint departure from the live state, in normalized policy units.
APPROACH_ENVELOPE = (6, 15, 26, 29, 9, 38)


def _vector(values, size, *, integer=False):
    if not isinstance(values, (tuple, list)) or len(values) != size:
        raise ValueError(f"Expected {size} values.")
    types = (int,) if integer else (int, float)
    if any(type(v) not in types or not isfinite(v) for v in values):
        raise ValueError("Invalid or non-finite vector component.")
    return tuple(values)


def _pose(xyz, rpy):
    x, y, z = xyz
    r, p, a = rpy
    cr, sr, cp, sp, ca, sa = cos(r), sin(r), cos(p), sin(p), cos(a), sin(a)
    return (
        (ca * cp, ca * sp * sr - sa * cr, ca * sp * cr + sa * sr, x),
        (sa * cp, sa * sp * sr + ca * cr, sa * sp * cr - ca * sr, y),
        (-sp, cp * sr, cp * cr, z),
        (0, 0, 0, 1),
    )


def _compose(a, b):
    return tuple(
        tuple(sum(x * y for x, y in zip(row, col)) for col in zip(*b)) for row in a
    )


def tool_xyz_mm(state, spans, model):
    """Nominal five-axis URDF chain. Gripper opening does not change the tool origin."""
    origins = model["origins_xyz_m_rpy_rad"]
    ticks = model["ticks_per_turn"]
    if len(origins) != 6 or type(ticks) is not int or ticks <= 0:
        raise ValueError("Expected five moving joints followed by a fixed tool frame.")
    zero = (0.0, 0.0, 0.0)
    frame = _pose(zero, zero)
    for i, (offset, rpy) in enumerate(origins):
        frame = _compose(frame, _pose(_vector(offset, 3), _vector(rpy, 3)))
        if i < 5:
            angle = state[i] * spans[i] / 200 * 2 * pi / ticks
            frame = _compose(frame, _pose(zero, (0.0, 0.0, angle)))
    return tuple(1000 * row[3] for row in frame[:3])


def plan_approach(run):
    """Convert a reviewed near-horizon action into small absolute encoder waypoints."""
    if run["schema_version"] != 1 or tuple(run["joint_order"]) != JOINTS:
        raise ValueError("Unsupported action format or joint order.")
    pixel_box(run["bbox_xyxy"], run["image_size"])
    state = _vector(run["state6"], 6)
    raw = _vector(run["state_counts"], 6, integer=True)
    lows = _vector(run["range_min"], 6, integer=True)
    highs = _vector(run["range_max"], 6, integer=True)
    if any(
        not 0 <= lo <= n <= hi <= 4095 or lo == hi
        for lo, n, hi in zip(lows, raw, highs)
    ):
        raise ValueError("Starting pose is outside the recorded calibration.")
    spans = tuple(hi - lo for lo, hi in zip(lows, highs))
    for i, (count, low, span) in enumerate(zip(raw, lows, spans)):
        observed = (
            100 * (count - low) / span if i == 5 else 200 * (count - low) / span - 100
        )
        if abs(state[i] - observed) > 0.4:
            raise ValueError("Encoder snapshot and policy input disagree.")
    actions = run["actions"]
    if len(actions) != 50:
        raise ValueError("Expected the checkpoint's 50-step action chunk.")
    actions = [_vector(action, 6) for action in actions]
    step = run["step_index"]
    if type(step) is not int or not 0 <= step < 8:
        raise ValueError("Select a reviewed action within the first eight steps.")
    chosen = actions[step]
    if any(abs(x) > 100 for x in chosen[:5]) or not 0 <= chosen[5] <= 100:
        raise ValueError("Action is outside the normalized joint limits.")
    if any(abs(x - y) > limit for x, y, limit in zip(chosen, state, APPROACH_ENVELOPE)):
        raise ValueError("Action leaves the observed local approach envelope.")

    # Keep pan, roll and gripper fixed; visual alignment owns jaw closure.
    mixed = (state[0], *chosen[1:4], *state[4:])
    before = tool_xyz_mm(state, spans, run["kinematics"])
    after = tool_xyz_mm(mixed, spans, run["kinematics"])
    delta = tuple(b - a for a, b in zip(before, after))
    if delta[2] < 4 or dist(before, after) > 32:
        raise ValueError("Nominal FK leaves the upward approach corridor.")
    counts = [round((mixed[i] - state[i]) * spans[i] / 200) for i in (1, 2, 3)]
    segments = max(1, ceil(max(abs(n) for n in counts) / 14))
    waypoints = [
        [start + round(n * t / segments) for start, n in zip(raw[1:4], counts)]
        for t in range(1, segments + 1)
    ]
    if any(
        not lows[i] <= v <= highs[i]
        for point in waypoints
        for i, v in enumerate(point, 1)
    ):
        raise ValueError("Interpolated waypoint leaves the calibrated encoder range.")
    return {
        "step_index": step,
        "pitch_joints": list(JOINTS[1:4]),
        "pitch_waypoints": waypoints,
        "nominal_tool_delta_mm": [round(x, 3) for x in delta],
        "first_action_requests_early_close": actions[0][5] < state[5] - 3,
    }
