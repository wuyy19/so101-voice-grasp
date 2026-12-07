"""Replay the SO-101 jaw contact criterion from a single closing attempt."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral


@dataclass(frozen=True)
class JawSample:
    t_ms: int
    position: int
    goal: int
    load: int
    current: int

    def __post_init__(self):
        values = self.t_ms, self.position, self.goal, self.load, self.current
        if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 0 for v in values):
            raise ValueError("expected nonnegative integer telemetry")
        if max(self.position, self.goal) > 4095 or self.load > 1023:
            raise ValueError("encoder or load is outside its raw register range")


def first_sustained_contact(
    samples: Iterable[JawSample], *, minimum_load: int
) -> JawSample | None:
    """Return the first qualifying sample, or None if the trace ends earlier.

    Smaller encoder counts close the jaw. Inputs are the measured position,
    read-back goal, unsigned load and unsigned current in raw servo units.
    Overload raises ValueError, matching the physical test's stop-before-contact
    order. This routine measures drive contact; lift evidence comes from vision.
    """
    if isinstance(minimum_load, bool) or not isinstance(minimum_load, Integral) or not 0 < minimum_load <= 205:
        raise ValueError("minimum_load must be in [1, 205]")

    window: deque[JawSample] = deque(maxlen=9)
    previous: JawSample | None = None
    high_current_since: int | None = None
    for sample in samples:
        if previous is not None:
            if sample.t_ms <= previous.t_ms:
                raise ValueError("timestamps must strictly increase")
            if sample.goal > previous.goal:
                raise ValueError("expected a closing attempt with descending goals")
            if sample.goal != previous.goal:
                window.clear()
            if sample.t_ms - previous.t_ms > 720:
                high_current_since = None
        previous = sample

        if sample.current <= 22:
            high_current_since = None
        elif high_current_since is None:
            high_current_since = sample.t_ms
        if (
            sample.load > 205
            or sample.current > 42
            or (high_current_since is not None and sample.t_ms - high_current_since > 180)
        ):
            raise ValueError("jaw feedback exceeds the recorded setup's operating limit")

        if sample.position - sample.goal < 8 or sample.load < minimum_load:
            window.clear()
            continue
        window.append(sample)
        # Each pressure step in the hardware run had a 720 ms observation budget.
        while sample.t_ms - window[0].t_ms > 720:
            window.popleft()
        if len(window) >= 5 and sample.t_ms - window[0].t_ms >= 350:
            positions = [s.position for s in window]
            if max(positions) - min(positions) <= 3:
                return sample
    return None
