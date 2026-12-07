"""Recompute trial checks from paired observations, encoder readings and release receipts."""

import itertools
from datetime import datetime, timedelta
from math import isfinite

from . import JOINTS


def _scalar(value, name):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"Expected a nonnegative finite number for {name}.")
    return value


def _six_ints(row):
    if (
        not isinstance(row, list)
        or len(row) != 6
        or any(type(n) is not int for n in row)
    ):
        raise ValueError("Expected six integer register values in joint_order.")
    return row


def _instant(text):
    if not isinstance(text, str):
        raise TypeError("A timezone-aware timestamp is required.")
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if t.utcoffset() is None:
        raise ValueError("Timestamp is missing its UTC offset.")
    return t


def review_window(stage, *, held):
    samples = stage["samples"]
    if not isinstance(samples, list) or len(samples) < 2:
        raise ValueError("A stability window requires paired observations.")
    indexes = [s["frame_id"] for s in samples]
    if any(type(i) is not int or i < 0 for i in indexes):
        raise ValueError("Frame IDs must be nonnegative integers.")
    times = [_scalar(s["time_s"], "time_s") for s in samples]
    if times[0] != 0 or any(b <= a for a, b in itertools.pairwise(times)):
        raise ValueError(
            "Expected strictly increasing times relative to the first pair."
        )
    max_gap = max(b - a for a, b in itertools.pairwise(times))
    front = max(
        _scalar(s["front_corner_drift_px"], "front corner drift") for s in samples
    )
    continuous = (
        all(b == a + 1 for a, b in itertools.pairwise(indexes)) and max_gap <= 0.35
    )
    result = {
        "paired_frames": len(samples),
        "span_s": times[-1],
        "max_frame_gap_s": round(max_gap, 4),
        "continuous": continuous,
        "front_max_corner_drift_px": front,
    }
    stable = continuous and times[-1] >= 3 and front <= 2
    if held:
        wrist = max(
            _scalar(s["wrist_feature_p90_drift_px"], "wrist drift") for s in samples
        )
        counts = [_six_ints(s["position_counts"]) for s in samples]
        ranges = [max(axis) - min(axis) for axis in zip(*counts)]
        result.update(wrist_max_p90_drift_px=wrist, joint_ranges_counts=ranges)
        stable = stable and wrist <= 2 and not any(ranges)
    result["stable"] = stable
    return result


def review_trial(data):
    """Evaluate recorded hold, placed-object stability, homing and torque-off checks.

    Pixel drift describes stability. Table clearance is assessed separately
    using the box's known dimensions and a reference pose on the tabletop.
    """
    if data["schema_version"] != 1 or tuple(data["joint_order"]) != JOINTS:
        raise ValueError("Unsupported evidence format or joint order.")
    hold = review_window(data["hold"], held=True)
    placement = review_window(data["placement"], held=False)
    contact = data["grip_contact"]
    contact_pos = _scalar(contact["position_counts"], "gripper contact counts")
    contact_command = _scalar(contact["command_counts"], "gripper command counts")
    feedback = data["placement"]["final_gripper_feedback_raw"]
    open_counts = _scalar(
        data["placement"]["gripper_open_counts"], "open gripper counts"
    )
    drive_unloaded = all(_scalar(feedback[k], k) == 0 for k in ("current", "load"))
    released = contact_command < contact_pos < open_counts and drive_unloaded
    placement.update(
        gripper_opened_counts=open_counts - contact_pos,
        unloaded=drive_unloaded,
        release_observed=released,
    )
    home = data["home"]
    targets, actual, tolerance = map(
        _six_ints,
        (home["target_counts"], home["actual_counts"], home["tolerance_counts"]),
    )
    if any(n <= 0 for n in tolerance):
        raise ValueError("Home-position tolerances must be positive.")
    errors = [pos - target for pos, target in zip(actual, targets)]
    settled = _scalar(home["stable_s"], "home stable time")
    within = all(abs(err) <= tol for err, tol in zip(errors, tolerance))
    homed = settled >= 5 and within
    torque = data["torque_off"]
    reads = [_six_ints(r) for r in torque["readbacks"]]
    if not reads or any(x not in (0, 1) for r in reads for x in r):
        raise ValueError("Expected binary torque-enable register readings.")
    all_off = len(reads) >= 3 and all(not any(r) for r in reads)
    no_alarm = not any(_six_ints(torque["status_codes"]))
    hold_end = _instant(data["hold"]["start_utc"]) + timedelta(seconds=hold["span_s"])
    place_start = _instant(data["placement"]["start_utc"])
    place_end = place_start + timedelta(seconds=placement["span_s"])
    chronological = hold_end <= place_start and place_end <= _instant(
        home["end_utc"]
    ) <= _instant(torque["recorded_at"])
    return {
        "hold": hold,
        "placement": placement,
        "home": {
            "errors_counts": errors,
            "stable_s": settled,
            "within_tolerance": within,
        },
        "torque_off": {
            "complete_reads": len(reads),
            "all_off": all_off,
            "zero_status_codes": no_alarm,
        },
        "chronological": chronological,
        "checks_passed": all(
            (
                hold["stable"],
                placement["stable"],
                released,
                homed,
                all_off,
                no_alarm,
                chronological,
            )
        ),
    }
