"""Timestamp-weighted AoI occupancy for sampled gaze and model event streams."""

from bisect import bisect_left
from collections import Counter
from math import isfinite
from typing import Iterable


UNTRACKED = "untracked"
MAX_FRAME_GAP_S = 0.100
GazeInterval = tuple[float, float, str]


def gaze_intervals(
    samples: Iterable[tuple[float, str | None]], *, sampled: bool,
) -> list[GazeInterval]:
    """Split camera intervals at their midpoint or hold a model state until its next event."""
    ordered = sorted((t, label) for t, label in dict(samples).items() if isfinite(t))
    intervals = []
    for (start, previous), (end, following) in zip(ordered, ordered[1:]):
        if sampled:
            half = min(end - start, MAX_FRAME_GAP_S) / 2
            intervals.append((start, start + half, previous or UNTRACKED))
            intervals.append((end - half, end, following or UNTRACKED))
        else:
            intervals.append((start, end, previous or UNTRACKED))
    return intervals


def gaze_seconds(
    intervals: list[GazeInterval], start: float, end: float,
) -> dict[str, float]:
    """Clip gaze intervals to a window and report uncovered time separately."""
    if end <= start:
        return {}
    lower = max(0, bisect_left(intervals, start, key=lambda row: row[0]) - 1)
    upper = bisect_left(intervals, end, key=lambda row: row[0])
    totals = Counter()
    for index in range(lower, upper):
        left, right, label = intervals[index]
        duration = min(right, end) - max(left, start)
        if duration > 0:
            totals[label] += duration
    totals[UNTRACKED] += max(0.0, (end - start) - sum(totals.values()))
    return dict(totals)
