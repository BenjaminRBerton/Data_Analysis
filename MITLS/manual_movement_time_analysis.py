"""Local HITLS video annotation server. Run with Python 3 and ffprobe installed."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import mimetypes
import re
import shutil
import sqlite3
import statistics
import subprocess
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
UI = Path(__file__).with_name("manual_movement_time_analysis")
DURATION_SLOTS = ("preparation", "initiation", "execution", "finish")
MEASUREMENT_FIELDS = (
    "id", "action", "scenario", "start_frame", "end_frame", "start_s", "end_s",
    "anchor_csv_s", "anchor_label", "offset_s", "note", "video_name", "duration_s", "entry_type",
    "source_action", "counted_in_summary",
)
MANUAL = re.compile(r"^\s*isa\s+customized-manual-action\s*$", re.I)
BUFFER = re.compile(r"^\s*[=+?\-][\w-]+>\s*$")
PRODUCTION = re.compile(r"^\s*\(p\s+([^\s()]+)", re.I)
SLOT = re.compile(r'^\s*([\w-]+)(?:\s+("(?:\\.|[^"\\])*"|\S+))?\s*$')


def parse_actions(path: Path) -> list[dict]:
    """Read each manual request, retaining repeated production definitions."""
    lines = path.read_text(encoding="utf-8").splitlines()
    clean = [re.split(r';(?=(?:[^"]*"[^"]*")*[^"]*$)', line, maxsplit=1)[0] for line in lines]
    actions, counts = [], Counter()
    production, goal, in_goal, on_lhs = "", {}, False, False
    for index, line in enumerate(clean):
        match = PRODUCTION.match(line)
        if match:
            production, goal, in_goal, on_lhs = match[1], {}, False, True
        elif line.strip() == "==>":
            in_goal = on_lhs = False
        elif BUFFER.match(line):
            in_goal = on_lhs and line.strip() == "=goal>"
        elif in_goal and (slot := SLOT.match(line)):
            if slot[1] in {"procedure", "task-object", "task-value"}:
                goal[slot[1]] = slot[2]
        if not (production and MANUAL.match(line)):
            continue
        fields = {}
        for item in clean[index + 1:]:
            if BUFFER.match(item) or item.lstrip().startswith(")"):
                break
            if slot := SLOT.match(item):
                fields[slot[1]] = slot[2]
        counts[production] += 1
        actions.append({
            "id": f"{production}:{counts[production]}",
            "production": production, "line": index + 1,
            "name": fields.get("name"),
            "parameters": [fields.get(f"para-{n}") for n in range(1, 5)],
            "durations": {slot: fields.get(f"{slot}-duration") for slot in DURATION_SLOTS},
            "goal": goal.copy(),
        })
    return actions


def load_actions(lisp: Path) -> list[dict]:
    """Keep the measurement catalog available when the active model is shorter."""
    reference = json.loads((UI / "reference_actions.json").read_text(encoding="utf-8"))
    actions = {
        action["id"]: action | {
            "lisp_status": "reference",
            "line": None,
            "durations": dict.fromkeys(DURATION_SLOTS),
        }
        for action in reference["actions"]
    }
    for action in parse_actions(lisp):
        model_production = action["production"]
        production = re.sub(r"^t-[ei]-", "", model_production)
        if model_production == "t-i-approve-rudder-trim-after-pfd":
            production = "start-rudder-trim-human-is-not-performer"
        key = f"{production}:{action['id'].rsplit(':', 1)[1]}"
        if actions.get(key, {}).get("model_production") == production:
            continue
        actions[key] = action | {
            "id": key, "production": production,
            "lisp_status": "current", "model_production": model_production,
        }
    return list(actions.values())


def normalized(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def value_equal(actual: str, expected: str) -> bool:
    try:
        return math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-6)
    except ValueError:
        return actual.strip().casefold() == expected.strip().casefold()


def goal_matches(goal_value: str | None, log_value: str) -> bool:
    return not goal_value or goal_value.startswith(("=", "?")) or normalized(goal_value) == normalized(log_value)


@dataclass(frozen=True)
class CueChannel:
    agent: str
    sources: tuple[str, ...]
    value: str | None = None
    not_value: str | None = None
    transition: bool = False
    rising_to: float | None = None

    def matches(self, event: dict) -> bool:
        if normalized(event["agent"]) != normalized(self.agent) or normalized(event["source"]) not in self.sources:
            return False
        value = event["value"]
        if self.value is not None and not value_equal(value, self.value):
            return False
        if self.not_value is not None and value_equal(value, self.not_value):
            return False
        if self.transition and event["previous"] is None:
            return False
        if self.rising_to is None:
            return True
        try:
            previous, current = float(event["previous"]), float(value)
        except (ValueError, TypeError):
            return False
        if self.rising_to == 0:
            return previous <= 0 < current
        return previous < self.rising_to <= current


@dataclass(frozen=True)
class TaskWindow:
    procedure: str = ""
    task: str = ""
    value: str = ""
    before: float = 10
    after: float = 1

    def matches(self, state: dict) -> bool:
        return all(goal_matches(expected, state[key]) for expected, key in (
            (self.procedure, "procedure"), (self.task, "task_object"), (self.value, "value"),
        ))


@dataclass(frozen=True)
class CueRule:
    channels: tuple[CueChannel, ...]
    tasks: tuple[TaskWindow, ...] = ()
    backup: tuple[TaskWindow, ...] = ()
    search_scenario: bool = False
    first_in_window: bool = False


def channel(agent: str, *sources: str, **filters) -> CueChannel:
    return CueChannel(agent, tuple(map(normalized, sources)), **filters)


def configure_actions(parsed: list[dict]) -> tuple[dict[str, dict], dict[str, CueRule], dict[str, str]]:
    aircraft, panel, shared = "Aircraft", "PanelListener", "Shared Interface"
    preflight, takeoff, failure, fire = "BEFORE TAKEOFF", "TAKEOFF", "ENG FAILURE DURING TAKEOFF", "ENGINE FIRE"
    gear = (
        TaskWindow(takeoff, "LANDING GEAR", "UP", before=5, after=3),
        TaskWindow(failure, "LANDING GEAR", "UP", before=10, after=3),
    )
    listed = {
        "acknowledge-master-warning": CueRule(
            (channel("Remote_Control_Agent", "master_warning"),),
            (TaskWindow(failure, "Alarm", "ANNOUNCE", before=30),), search_scenario=True,
        ),
        "pfd-trim-positive-slip": CueRule(
            (channel("Pedestal", "yaw"),),
            (TaskWindow(failure, "Rudder", "TRIM", before=35),),
            (TaskWindow(failure, "Climb", "TO A SAFE ALTITUDE", before=0, after=25),),
            first_in_window=True,
        ),
        "pitot-heat-take-action": CueRule((channel(panel, "PITOT_HEAT", "PITO_HEAT"),)),
        "left-engine-anti-ice-take-action": CueRule(
            (channel(panel, "PROP", "SURFACE"),),
            (TaskWindow(preflight, "ENGINE ANTI-ICE Switches", "AS REQUIRED", before=20),),
        ),
        "pax-safety-take-action": CueRule((
            channel(aircraft, "pax_safety", value="1"), channel(panel, "BEACON"),
        )),
        "anti-coll-light-take-action": CueRule((channel(panel, "STROBE"),)),
        "landing-lights-take-action": CueRule((channel(panel, "LAND"),)),
        "select-altitude-preset-as-cleared-take-action": CueRule(
            (channel(aircraft, "alt_sel", value="50"),),
            (TaskWindow("LINE-UP AND HOLD", "Select Altitude", "PRESET AS CLEARED", before=180, after=35),),
        ),
        "start-brake-release-task": CueRule(
            (channel(aircraft, "parkBrake", transition=True),),
            backup=(TaskWindow(takeoff, "Airspeed's alive", "ANNOUNCE", before=6, after=2),),
        ),
        "takeoff-landing-gear-up-action": CueRule((channel(aircraft, "controlGear", value="0"),), gear),
        "start-rudder-trim-human-is-not-performer": CueRule((channel("RudderTrimAgent", "trim_status"),)),
        "autopilot-is-not-spd-mode-human-performer": CueRule(
            (channel(aircraft, "speed_mode", value="2"),),
            (TaskWindow(failure, "Autopilot", "SET SPD MODE", before=30),),
        ),
        "autopilot-is-not-hdg-mode-human-performer": CueRule(
            (channel(aircraft, "heading_mode", value="2"),),
        ),
        "autopilot-hdg-mode-off-course-of-current-runway-retrieved": CueRule(
            (channel(aircraft, "heading_sel", not_value="0"),),
            backup=(TaskWindow("LINE-UP AND HOLD", "Select Altitude", "PRESET AS CLEARED", before=310),),
        ),
        "autopilot-is-not-engaged-human-performer": CueRule(
            (channel(aircraft, "flight_director", value="2"),),
            (TaskWindow(failure, "Autopilot", "ENGAGE", before=45, after=15),),
        ),
        "flaps-handle-up-retract": CueRule(
            (channel(panel, "FLAPS", value="0"),),
            backup=(
                TaskWindow(failure, "LANDING GEAR", "UP", before=35, after=35),
                TaskWindow(takeoff, "LANDING GEAR", "UP", before=0, after=25),
            ),
        ),
        "atc-contact-mayday-autonomy-performer-approve": CueRule(
            (channel(shared, "task_approval"),), (TaskWindow(failure, "ATC", "CONTACT", before=0),),
        ),
        "throttle-affected-engine-idle-trust-tars-left": CueRule(
            (channel(aircraft, "l_throttle", "r_throttle", transition=True),),
            (TaskWindow(fire, "Throttle (affected engine)", "IDLE", before=90),),
        ),
        "start-fuel-boost-switch-off-task-tars-input-left": CueRule(
            (channel(aircraft, "l_fuel_boost", "r_fuel_boost", "fuel_boost_l", "fuel_boost_r", transition=True),),
        ),
        "bottle-on-take-action": CueRule((channel(aircraft, "l_bottle_arm", "r_bottle_arm", transition=True),)),
        "test-knob-off-take-action": CueRule(
            (channel(aircraft, "test_knob", value="1", transition=True),),
        ),
        "test-knob-on-take-action": CueRule(
            (channel(aircraft, "test_knob", value="0", transition=True),),
            (TaskWindow(fire, "Test", "FIRE WARN", after=12),),
        ),
        "atc-contact-panpan-autonomy-performer-approve": CueRule(
            (channel(shared, "task_approval"),),
            (TaskWindow("DECLARE PANPAN", "ATC", "ANNOUNCE PANPAN AND REQUEST VECTOR", before=0),),
        ),
    }
    counterparts = {
        "pfd-trim-positive-slip": ("pfd-trim-negative-slip",),
        "left-engine-anti-ice-take-action": (
            "left-engine-anti-ice-take-action-from-atis",
            "engine-right-anti-ice-take-action", "engine-right-anti-ice-take-action-from-atis",
        ),
        "throttle-affected-engine-idle-trust-tars-left": ("throttle-affected-engine-idle-trust-tars-right",),
        "start-fuel-boost-switch-off-task-tars-input-left": ("start-fuel-boost-switch-off-task-tars-input-right",),
    }
    labels = {
        "pfd-trim-positive-slip": "pfd-trim-positive/negative-slip",
        "left-engine-anti-ice-take-action": "engine-anti-ice-take-action (left/right)",
        "throttle-affected-engine-idle-trust-tars-left": "throttle-affected-engine-idle-trust-tars (left/right)",
        "start-fuel-boost-switch-off-task-tars-input-left": "start-fuel-boost-switch-off (left/right)",
    }
    actions, rules, aliases = {}, {}, {}
    by_production = defaultdict(list)
    for action in parsed:
        by_production[action["production"]].append(action)
    for action in parsed:
        production = action["production"]
        rule = listed.get(production)
        if production.startswith("throttles-to-detent-"):
            target = float(action["parameters"][1])
            rule = CueRule((channel(aircraft, "controlThrottle", rising_to=0 if target <= 0.1 else target),))
        if rule is None:
            continue
        key = action["id"]
        members = [
            item for name in counterparts.get(production, ()) for item in by_production[name]
        ]
        actions[key] = action | {
            "label": labels.get(production, production),
            "productions": [production, *(item["production"] for item in members)],
            "source_actions": [key, *(item["id"] for item in members)],
        }
        rules[key] = rule
        aliases.update(dict.fromkeys(actions[key]["source_actions"], key))
    return actions, rules, aliases


def discover_scenarios(root: Path) -> dict[str, dict]:
    scenarios = {}
    for folder in sorted(root.glob("P*/scenarios")):
        pid = folder.parent.name
        if not re.fullmatch(r"P\d+", pid):
            continue
        grouped = {}
        for path in sorted(folder.iterdir()):
            match = re.fullmatch(r"(scenario_.+)_(ingescape\.csv|back\.mp4)", path.name, re.I)
            if match:
                grouped.setdefault(match[1], {})["csv" if path.suffix == ".csv" else "video"] = path
        for name, files in grouped.items():
            sync = folder / f"{name}_back.sync.json"
            offset = None
            if sync.is_file():
                try:
                    value = float(json.loads(sync.read_text(encoding="utf-8"))["offset_s"])
                    offset = value if math.isfinite(value) else None
                except (ValueError, TypeError, KeyError, OSError):
                    pass
            key = f"{pid}/{name}"
            scenarios[key] = {
                "id": key, "participant": pid, "name": name,
                "csv": files.get("csv"), "video": files.get("video"), "offset_s": offset,
            }
    return scenarios


def log_rows(path: Path):
    """Yield Ingescape events relative to the first valid timestamp, as in timeline.html."""
    origin = None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=";")
        header = next(reader, [])
        if len(header) < 7 or header[1] not in {"timestamp", "relative_time_us"}:
            raise ValueError(f"Unrecognized Ingescape header in {path.name}")
        scale = 1_000_000 if header[1] == "relative_time_us" else 1
        for row in reader:
            if len(row) < 6:
                continue
            try:
                stamp = float(row[1]) / scale
            except ValueError:
                continue
            if not math.isfinite(stamp) or stamp < 0:
                continue
            if origin is None:
                origin = stamp
            agent, source = row[2].strip(), row[3].strip()
            value = row[6].strip() if len(row) > 6 else ""
            yield stamp - origin, agent, source, row[4], value


@lru_cache(maxsize=4)
def read_log(path: Path, _mtime_ns: int, cockpit_agents: frozenset[str]) -> tuple[list[dict], list[dict]]:
    events, states, previous = [], [], {}
    for time, agent, source, event_type, value in log_rows(path):
        if (agent, source) == ("TARS Agent", "current_state"):
            try:
                data = json.loads(value)
            except ValueError:
                continue
            if isinstance(data, dict):
                state = {key: str(data.get(key) or "") for key in ("procedure", "task_object", "value")}
                if not states or any(states[-1][key] != val for key, val in state.items()):
                    states.append({"time": time, **state})
        elif normalized(agent) in cockpit_agents:
            key = agent, source
            last = previous.get(key)
            changed = last is not None and not value_equal(value, last)
            # Consecutive repeated values are telemetry samples, not new actions.
            if last is None or changed or event_type == "5" or (
                normalized(agent) == "sharedinterface" and normalized(source) == "taskapproval"
            ):
                events.append({
                    "time": time, "agent": agent, "source": source,
                    "value": value, "previous": last,
                })
            previous[key] = value
    return sorted(states, key=lambda r: r["time"]), sorted(events, key=lambda r: r["time"])


@lru_cache(maxsize=8)
def log_channels(path: Path, _mtime_ns: int) -> dict[str, list[str]]:
    channels = defaultdict(set)
    for _, agent, source, _, _ in log_rows(path):
        if agent and source:
            channels[agent].add(source)
    return {agent: sorted(channels[agent], key=str.casefold)
            for agent in sorted(channels, key=str.casefold)}


@lru_cache(maxsize=8)
def channel_events(path: Path, _mtime_ns: int, agent: str, source: str) -> tuple[list[float], list[str]]:
    rows = sorted(
        ((time, value) for time, a, s, _, value in log_rows(path) if (a, s) == (agent, source)),
        key=lambda row: row[0],
    )
    return [time for time, _ in rows], [value for _, value in rows]


def browse_log(path: Path, query: dict[str, str], route: str) -> dict:
    mtime = path.stat().st_mtime_ns
    if route == "/api/log-channels":
        return log_channels(path, mtime)
    agent, source = query["agent"], query["source"]
    times, values = channel_events(path, mtime, agent, source)
    if route == "/api/log-values":
        unique = set(values)
        return {"values": sorted(unique, key=str.casefold)[:200], "total": len(unique)}
    if route == "/api/log-events":
        expected = query.get("value")
        return {"events": [
            (time, index, value) for index, (time, value) in enumerate(zip(times, values))
            if expected is None or value == expected
        ]}
    start, end = float(query["start"]), float(query["end"])
    if not math.isfinite(start) or not math.isfinite(end):
        raise ValueError("Video bounds must be finite.")
    first = max(bisect_left(times, start), int(query.get("after_index", "-1")) + 1)
    expected = query.get("value")
    for index in range(first, bisect_left(times, end)):
        if expected is None or values[index] == expected:
            return {"cue": {
                "time": times[index], "index": index,
                "label": f"{agent} / {source} = {values[index] or '(empty value)'}",
            }}
    return {"cue": None}


def candidates(action: dict, rule: CueRule, states: list[dict], events: list[dict]) -> list[dict]:
    """Rank mapped events first and retain task onsets as separate jump targets."""
    goal = action["goal"]
    tasks = rule.tasks or (TaskWindow(*(goal.get(key) or "" for key in ("procedure", "task-object", "task-value"))),)
    windows = [[], []]
    for i, state in enumerate(states):
        start = state["time"]
        end = states[i + 1]["time"] if i + 1 < len(states) else start + 30
        onset = {
            "time": start, "kind": "task onset",
            "label": " / ".join(state[k] for k in ("procedure", "task_object", "value")), "context": "",
        }
        for priority, specs in enumerate((tasks, rule.backup)):
            for spec in specs:
                if spec.matches(state):
                    windows[priority].append((spec, onset, end))
    onsets = {onset["time"]: onset for _, onset, _ in (windows[0] or windows[1])}
    result = []
    for event in events:
        channel_index = next((i for i, spec in enumerate(rule.channels) if spec.matches(event)), None)
        if channel_index is None:
            continue
        time = event["time"]
        matches = [
            (priority, max(onset["time"] - time, time - end, 0), onset["time"], onset["label"])
            for priority, group in enumerate(windows)
            for spec, onset, end in group
            if onset["time"] - spec.before <= time < end + spec.after
        ]
        if matches:
            priority, distance, onset_time, context = min(matches)
            if onsets and onset_time not in onsets:
                nearest = min(onsets.values(), key=lambda onset: abs(onset["time"] - time))
                onset_time, context = nearest["time"], nearest["label"]
        elif rule.search_scenario:
            priority, distance = len(windows), 0
            nearest = min(onsets.values(), key=lambda onset: abs(onset["time"] - time), default=None)
            onset_time, context = (nearest["time"], nearest["label"]) if nearest else (None, "")
        else:
            continue
        result.append(((priority, channel_index, 0 if rule.first_in_window else distance, time), {
            "time": time, "kind": "mapped control",
            "label": f'{event["agent"]} / {event["source"]} = {event["value"] or "(empty value)"}',
            "context": context, "task_onset": onset_time,
        }))
    return [event for _, event in sorted(result, key=lambda entry: entry[0])] + list(onsets.values())


@lru_cache(maxsize=8)
def video_frames(path: Path, _mtime_ns: int) -> dict:
    """Index decoded presentation timestamps for variable-rate and constant-rate videos."""
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_frames", "-show_format",
        "-show_entries", "frame=best_effort_timestamp_time:format=start_time,duration",
        "-of", "json", str(path),
    ], check=True, capture_output=True, text=True, timeout=180)
    data = json.loads(result.stdout)
    metadata = data.get("format", {})
    origin = float(metadata.get("start_time", "0"))
    frames = [round(float(frame["best_effort_timestamp_time"]) - origin, 6)
              for frame in data.get("frames", []) if "best_effort_timestamp_time" in frame]
    if not frames or any(b <= a for a, b in zip(frames, frames[1:])):
        raise ValueError("Video frame timestamps are missing or non-increasing.")
    return {"frames": frames, "duration": float(metadata["duration"])}


class Project:
    def __init__(self, hitls: Path, lisp: Path, db: Path):
        self.actions, self.cue_rules, self.action_aliases = configure_actions(load_actions(lisp))
        self.scenarios = discover_scenarios(hitls)
        latency_rules = json.loads((ROOT / "model_validation/action_latency_mapping.json").read_text())["rules"]
        self.cockpit_agents = frozenset({
            *(normalized(event["agent"]) for rule in latency_rules for event in rule.get("human_events", [])),
            *(normalized(spec.agent) for rule in self.cue_rules.values() for spec in rule.channels),
        })
        self.db = db
        db.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS measurements (
                    id INTEGER PRIMARY KEY, action TEXT NOT NULL, scenario TEXT NOT NULL,
                    start_frame INTEGER NOT NULL, end_frame INTEGER NOT NULL,
                    start_s REAL NOT NULL, end_s REAL NOT NULL, anchor_csv_s REAL,
                    anchor_label TEXT NOT NULL, offset_s REAL, note TEXT NOT NULL,
                    video_name TEXT NOT NULL,
                    UNIQUE(action, scenario, start_frame, end_frame)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS manual_durations (
                    id INTEGER PRIMARY KEY, action TEXT NOT NULL,
                    duration_s REAL NOT NULL CHECK(duration_s >= 0), note TEXT NOT NULL
                )
            """)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db)
        connection.row_factory = sqlite3.Row
        return connection

    def measurements(self) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute("""
                SELECT id, action, scenario, start_frame, end_frame, start_s, end_s,
                       anchor_csv_s, anchor_label, offset_s, note, video_name,
                       end_s - start_s AS duration_s, 'video' AS entry_type
                FROM measurements
                UNION ALL
                SELECT id, action, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                       note, NULL, duration_s, 'manual' AS entry_type
                FROM manual_durations
                ORDER BY entry_type DESC, scenario, start_frame, id
            """)
            return self.merge_measurements([dict(row) for row in rows])

    def merge_measurements(self, rows: list[dict]) -> list[dict]:
        """Group saved sides without rewriting the underlying measurement IDs or data."""
        videos = defaultdict(list)
        for row in rows:
            source = row["source_action"] = row["action"]
            action = row["action"] = self.action_aliases.get(source, source)
            row["counted_in_summary"] = action in self.actions
            if row["entry_type"] == "video" and row["counted_in_summary"]:
                videos[action].append(row)

        for group in videos.values():
            by_start = defaultdict(list)
            for row in sorted(group, key=lambda row: row["id"]):
                key = (row["scenario"], row["start_frame"])
                if any(
                    other["source_action"] != row["source_action"]
                    and abs(other["end_frame"] - row["end_frame"]) <= 1
                    for other in by_start[key]
                ):
                    row["counted_in_summary"] = False
                else:
                    by_start[key].append(row)

        # Legacy opposite-side manual entries were used to mirror video durations.
        # Pair each close match once and keep both records available for editing.
        pairs = set()
        for row in rows:
            if row["entry_type"] != "manual" or row["action"] == row["source_action"]:
                continue
            possible = [
                other for other in videos[row["action"]]
                if other["counted_in_summary"] and other["source_action"] != row["source_action"]
                and other["id"] not in pairs and abs(other["duration_s"] - row["duration_s"]) <= 0.01
            ]
            if possible:
                best = min(possible, key=lambda other: abs(other["duration_s"] - row["duration_s"]))
                pairs.add(best["id"])
                row["counted_in_summary"] = False
        return rows

    def summary(self, rows: list[dict]) -> list[dict]:
        grouped = defaultdict(list)
        for row in rows:
            if row["counted_in_summary"]:
                grouped[row["action"]].append(row["duration_s"])
        return [action | {
            "n": len(values), "mean_s": statistics.mean(values) if values else None,
            "sd_s": statistics.stdev(values) if len(values) > 1 else None,
        } for key, action in self.actions.items() for values in [grouped[key]]]

    def stored_action(self, connection: sqlite3.Connection, table: str, row_id: int, action: str) -> str:
        if table == "measurements":
            query = "SELECT action FROM measurements WHERE id=?"
        else:
            query = "SELECT action FROM manual_durations WHERE id=?"
        row = connection.execute(query, (row_id,)).fetchone()
        if row is None or self.action_aliases.get(row["action"], row["action"]) != action:
            raise ValueError("This measurement no longer exists for the selected action.")
        return row["action"]

    def save(self, data: dict) -> int:
        if not isinstance(data, dict):
            raise ValueError("Expected a measurement object.")
        if data.get("entry_type") == "manual":
            return self.save_manual_duration(data)
        action, scenario = data["action"], data["scenario"]
        self.actions[action]
        video = self.scenarios[scenario]["video"]
        if video is None:
            raise ValueError("The scenario has no cockpit video.")
        table = video_frames(video, video.stat().st_mtime_ns)["frames"]
        start, end = data["start_frame"], data["end_frame"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end < len(table):
            raise ValueError("Choose a start frame and a later end frame.")
        anchor, offset = data.get("anchor_csv_s"), data.get("offset_s")
        for value in (anchor, offset):
            if value is not None and (not isinstance(value, (float, int)) or not math.isfinite(value)):
                raise ValueError("Anchor and sync offset must be finite numbers.")
        fields = (action, scenario, start, end, table[start], table[end], anchor,
                  str(data.get("anchor_label", "")), offset, str(data.get("note", "")), video.name)
        with self.connect() as connection:
            if data.get("id") is None:
                cursor = connection.execute(
                    """INSERT INTO measurements
                    (action,scenario,start_frame,end_frame,start_s,end_s,anchor_csv_s,anchor_label,offset_s,note,video_name)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?)""", fields)
                return cursor.lastrowid
            stored = self.stored_action(connection, "measurements", data["id"], action)
            cursor = connection.execute(
                """UPDATE measurements SET action=?,scenario=?,start_frame=?,end_frame=?,
                start_s=?,end_s=?,anchor_csv_s=?,anchor_label=?,offset_s=?,note=?,video_name=?
                WHERE id=? AND action=? AND scenario=?""", (stored, *fields[1:], data["id"], stored, scenario))
            if cursor.rowcount != 1:
                raise ValueError("This measurement no longer exists for the selected action and scenario.")
            return data["id"]

    def save_manual_duration(self, data: dict) -> int:
        action = data["action"]
        self.actions[action]
        duration = data["duration_s"]
        if type(duration) not in (int, float) or not 0 <= duration < math.inf:
            raise ValueError("Enter a finite duration of at least zero seconds.")
        note = str(data.get("note", ""))
        with self.connect() as connection:
            if data.get("id") is None:
                cursor = connection.execute(
                    "INSERT INTO manual_durations (action, duration_s, note) VALUES (?, ?, ?)",
                    (action, duration, note),
                )
                return cursor.lastrowid
            stored = self.stored_action(connection, "manual_durations", data["id"], action)
            cursor = connection.execute(
                "UPDATE manual_durations SET duration_s=?, note=? WHERE id=? AND action=?",
                (duration, note, data["id"], stored),
            )
            if cursor.rowcount != 1:
                raise ValueError("This manual duration no longer exists for the selected action.")
            return data["id"]

    def delete_measurement(self, data: dict) -> int:
        if not isinstance(data, dict) or type(data.get("id")) is not int:
            raise ValueError("Expected a saved measurement ID.")
        tables = {"video": "measurements", "manual": "manual_durations"}
        table = tables.get(data.get("entry_type"))
        if table is None:
            raise ValueError("Unknown measurement type.")
        with self.connect() as connection:
            stored = self.stored_action(connection, table, data["id"], data["action"])
            cursor = connection.execute(f"DELETE FROM {table} WHERE id=? AND action=?", (data["id"], stored))
            if cursor.rowcount != 1:
                raise ValueError("This measurement no longer exists for the selected action.")
        return data["id"]


class Handler(BaseHTTPRequestHandler):
    project: Project

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        host = self.headers.get("Host", "").partition(":")[0].lower()
        if host not in {"localhost", "127.0.0.1"}:
            self.send_error(HTTPStatus.FORBIDDEN, "Use the local address printed by the server.")
            return False
        return True

    def reply(self, body: bytes, mime: str, filename: str | None = None) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def json(self, data: object) -> None:
        self.reply(json.dumps(data, ensure_ascii=False, allow_nan=False).encode(), "application/json; charset=utf-8")

    def serve_video(self, video: Path) -> None:
        size = video.stat().st_size
        start, end, status = 0, size - 1, HTTPStatus.OK
        if header := self.headers.get("Range"):
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
            if match and (match[1] or match[2]):
                start = int(match[1]) if match[1] else max(0, size - int(match[2]))
                end = min(end, int(match[2])) if match[1] and match[2] else end
            if not match or not (match[1] or match[2]) or not 0 <= start <= end < size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = HTTPStatus.PARTIAL_CONTENT
        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with video.open("rb") as stream:
            stream.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = stream.read(min(remaining, 1024 * 1024))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def get(self) -> None:
        url = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
        project = self.project
        if url.path in {"/", "/app.js", "/style.css"}:
            path = UI / ("index.html" if url.path == "/" else url.path[1:])
            self.reply(path.read_bytes(), (mimetypes.guess_type(path)[0] or "text/plain") + "; charset=utf-8")
        elif url.path in {"/api/catalog", "/api/summary.csv", "/api/measurements.csv"}:
            rows = project.measurements()
            summary = project.summary(rows)
            if url.path == "/api/catalog":
                self.json({"actions": summary, "measurements": rows, "scenarios": [
                    item | {
                        "csv": bool(item["csv"]), "video": bool(item["video"]),
                        "video_name": item["video"].name if item["video"] else None,
                    }
                    for item in project.scenarios.values()
                ]})
                return
            if url.path == "/api/summary.csv":
                rows = [{
                    "action": row["id"], "production": row["production"],
                    "source_productions": " | ".join(row["productions"]),
                    "lisp_status": row["lisp_status"], "lisp_line": row["line"],
                    "model_production": row.get("model_production"),
                    "command": row["name"], **{f"para_{i}": p for i, p in enumerate(row["parameters"], 1)},
                    **{f"model_{key}_s": value for key, value in row["durations"].items()},
                    "n": row["n"], "mean_s": row["mean_s"], "sd_s": row["sd_s"],
                } for row in summary]
            output = io.StringIO()
            fields = list(rows[0]) if url.path == "/api/summary.csv" and rows else MEASUREMENT_FIELDS
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            self.reply(output.getvalue().encode(), "text/csv; charset=utf-8", url.path.rsplit("/", 1)[-1])
        elif url.path in {"/api/log-channels", "/api/log-values", "/api/log-next", "/api/log-events"}:
            item = project.scenarios[query["scenario"]]
            if item["csv"] is None:
                self.send_error(HTTPStatus.NOT_FOUND, "No Ingescape CSV for this scenario.")
                return
            self.json(browse_log(item["csv"], query, url.path))
        elif url.path in {"/api/video", "/api/frames", "/api/cues"}:
            item = project.scenarios[query["scenario"]]
            if url.path == "/api/cues":
                action = project.actions[query["action"]]
                log = item["csv"]
                states, events = read_log(log, log.stat().st_mtime_ns, project.cockpit_agents) if log else ([], [])
                cues = candidates(action, project.cue_rules[action["id"]], states, events)
                onsets = [cue for cue in cues if cue["kind"] == "task onset"]
                if search := query.get("search", "").casefold().split():
                    hits = []
                    for rows, kind, fields in (
                        (states, "task onset", ("procedure", "task_object", "value")),
                        (events, "log event", ("agent", "source", "value")),
                    ):
                        for row in rows:
                            label = " / ".join(row[field] for field in fields)
                            if all(word in label.casefold() for word in search):
                                hits.append({"time": row["time"], "kind": kind, "label": label, "context": ""})
                    hits.sort(key=lambda row: row["time"])
                    self.json({"cues": hits[:200], "total": len(hits), "task_onsets": onsets})
                else:
                    self.json({"cues": cues, "total": len(cues), "task_onsets": onsets})
            elif item["video"] is None:
                self.send_error(HTTPStatus.NOT_FOUND, "No cockpit video for this scenario.")
            elif url.path == "/api/video":
                self.serve_video(item["video"])
            else:
                video = item["video"]
                self.json(video_frames(video, video.stat().st_mtime_ns))
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_GET(self) -> None:
        try:
            self.get()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except KeyError:
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown action or scenario.")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.send_error(HTTPStatus.UNPROCESSABLE_ENTITY, str(error))

    def do_POST(self) -> None:
        # JSON-only writes to the loopback application; cross-origin form posts are rejected.
        if self.path not in {"/api/measurements", "/api/measurements/delete"} or self.headers.get_content_type() != "application/json":
            self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32_768:
                raise ValueError("Invalid request size.")
            data = json.loads(self.rfile.read(length))
            operation = self.project.delete_measurement if self.path.endswith("/delete") else self.project.save
            self.json({"id": operation(data)})
        except (ValueError, KeyError, TypeError, sqlite3.IntegrityError, subprocess.SubprocessError) as error:
            self.send_error(HTTPStatus.BAD_REQUEST, str(error))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hitls", type=Path, default=ROOT / "HITLS")
    parser.add_argument("--lisp", type=Path, default=ROOT / "QN_ACTR_Model_Initialization_HAT.lisp")
    parser.add_argument("--db", type=Path, default=ROOT / "MITLS/output/manual_movement_time_analysis.sqlite3")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not shutil.which("ffprobe"):
        parser.error("ffprobe is required to index video frames (installed with FFmpeg).")
    Handler.project = Project(args.hitls, args.lisp, args.db)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Manual movement time analysis: http://127.0.0.1:{server.server_port}")
        print(f"Measurements: {args.db.resolve()}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
