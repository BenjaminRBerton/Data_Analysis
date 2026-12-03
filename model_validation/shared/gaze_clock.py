"""Align MITLS Cassandra task timestamps with archived ACT-R gaze timestamps."""

from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from math import isfinite
from pathlib import Path
from statistics import median

_PRODUCTION = re.compile(r"^\s*([\d.]+)\s+PROCEDURAL\s+PRODUCTION-SELECTED\s+(\S+)")
_ENCODING = re.compile(r"^\s*([\d.]+)\s+VISION\s+Encoding-complete\s+(\S+)")
_MIN_ANCHORS = 20
_MAX_ANCHOR_ERROR_S = 0.25


@dataclass
class GazeClock:
    status: str
    detail: str = ""
    cassandra_origin_s: float | None = None
    trace_offset_s: float | None = None
    matched_productions: int = 0
    csv_productions: int = 0
    trace_productions: int = 0
    consistent_fraction: float | None = None
    median_anchor_error_s: float | None = None
    gaze_encodings_matched: int = 0
    gaze_samples: int = 0


def _csv_productions(path: Path) -> tuple[float | None, list[tuple[float, str]]]:
    events = []
    origin = None
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        fields = reader.fieldnames or []
        field, scale = ("timestamp", 1) if "timestamp" in fields else ("relative_time_us", 1_000_000)
        for row in reader:
            try:
                time = float(row[field]) / scale
            except (KeyError, TypeError, ValueError):
                continue
            if not isfinite(time):
                continue
            if origin is None:
                origin = time
            if row.get("agent") == "Cognitive_Model" and row.get("source") == "production_selected":
                events.append((time - origin, row["value"].strip().casefold()))
    return origin, sorted(events, key=lambda event: event[0])


def _trace_events(path: Path) -> tuple[list[tuple[float, str]], Counter]:
    productions, encodings = [], Counter()
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if match := _PRODUCTION.match(line):
                productions.append((float(match[1]), match[2].casefold()))
            elif match := _ENCODING.match(line):
                encodings[(float(match[1]), match[2])] += 1
    return productions, encodings


def _eye_samples(path: Path) -> Counter:
    samples = Counter()
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            fields = line.rstrip().split("\t")
            if len(fields) >= 7:
                try:
                    samples[(float(fields[0]), fields[1])] += 1
                except ValueError:
                    continue
    return samples


def align_mitls_gaze_clock(run: Path) -> GazeClock:
    """Estimate trace seconds minus relative Cassandra seconds from shared events."""
    status = GazeClock("unaligned")
    try:
        origin, csv_productions = _csv_productions(run / "team-analyzer" / "cassandra_converted.csv")
        trace, encodings = _trace_events(run / "trace_analyzer" / "trace.txt")
        eyes = _eye_samples(run / "eye_movement" / "results_eye_movement.txt")
    except OSError as error:
        status.detail = f"missing or unreadable input: {Path(error.filename).name if error.filename else error.strerror}"
        return status

    status.cassandra_origin_s = origin
    status.csv_productions = len(csv_productions)
    status.trace_productions = len(trace)
    status.gaze_samples = sum(eyes.values())
    status.gaze_encodings_matched = sum((eyes & encodings).values())
    if not status.gaze_samples or status.gaze_encodings_matched < 0.9 * status.gaze_samples:
        status.detail = "fewer than 90% of gaze events matched the trace encoding timestamps and locations"
        return status

    matcher = SequenceMatcher(
        None, [name for _, name in csv_productions], [name for _, name in trace], autojunk=False,
    )
    # Short accidental matches in a repetitive trace are weak clock anchors.
    offsets = [
        trace[b + i][0] - csv_productions[a + i][0]
        for a, b, size in matcher.get_matching_blocks() if size >= 5
        for i in range(size)
    ]
    status.matched_productions = len(offsets)
    if len(offsets) < max(_MIN_ANCHORS, 0.7 * max(len(csv_productions), len(trace))):
        status.detail = "insufficient matching production sequence"
        return status
    offset = median(offsets)
    errors = [abs(value - offset) for value in offsets]
    status.median_anchor_error_s = median(errors)
    status.consistent_fraction = sum(error <= _MAX_ANCHOR_ERROR_S for error in errors) / len(errors)
    if status.consistent_fraction < 0.8:
        status.detail = "production anchors do not support a stable clock offset"
        return status
    status.status = "aligned"
    status.trace_offset_s = offset
    return status
