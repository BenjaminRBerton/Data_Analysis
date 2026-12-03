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


def normalized(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def value_equal(actual: str, expected: str) -> bool:
    try:
        return math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-6)
    except ValueError:
        return actual.strip().casefold() == expected.strip().casefold()


def goal_matches(goal_value: str | None, log_value: str) -> bool:
    return not goal_value or goal_value.startswith(("=", "?")) or normalized(goal_value) == normalized(log_value)


def action_rules(action: dict, rules: list[dict]) -> list[dict]:
    source, value, *_ = action["parameters"]
    if action["name"] == "agent-actuate-trim-rudder":
        source, value = "trim_rudder", None
    if not source or source.startswith("="):
        return []
    return [
        rule for rule in rules
        if any(
            spec["source"] == source and (
                not spec.get("values") or not value or value.startswith("=")
                or any(value_equal(value, expected) for expected in spec["values"])
            )
            for spec in rule.get("model_events", [])
        )
    ]


def matches_event(event: dict, spec: dict) -> bool:
    return (
        event["agent"] == spec["agent"] and event["source"] == spec["source"]
        and (not spec.get("requires_value_change") or event["changed"])
        and (not spec.get("values") or any(value_equal(event["value"], v) for v in spec["values"]))
        and (not spec.get("value_prefixes") or event["value"].casefold().startswith(
            tuple(prefix.casefold() for prefix in spec["value_prefixes"])
        ))
    )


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
        elif agent in cockpit_agents:
            key = agent, source
            changed = key in previous and not value_equal(value, previous[key])
            # Consecutive repeated values are telemetry samples, not new actions.
            if key not in previous or changed or event_type == "5":
                events.append({
                    "time": time, "agent": agent, "source": source,
                    "value": value, "changed": changed,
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


def candidates(action: dict, rules: list[dict], states: list[dict], events: list[dict]) -> list[dict]:
    """Propose logged controls in mapped task windows and label weaker task cues."""
    result = {}
    mapped = action_rules(action, rules)
    channels = {(spec["agent"], spec["source"])
                for rule in mapped for spec in rule.get("human_events", [])}
    control_events = [e for e in events if (e["agent"], e["source"]) in channels]
    times = [e["time"] for e in control_events]
    goal = action["goal"]
    use_task_hint = goal.get("task-object") and not goal["task-object"].startswith(("=", "?"))
    for i, state in enumerate(states):
        start = state["time"]
        end = states[i + 1]["time"] if i + 1 < len(states) else start + 30
        key = tuple(normalized(state[k]) for k in ("procedure", "task_object", "value"))
        task_label = f'{state["procedure"]} / {state["task_object"]} / {state["value"]}'
        goal_compatible = all(goal_matches(goal.get(lisp_key), state[log_key]) for lisp_key, log_key in (
            ("procedure", "procedure"), ("task-object", "task_object"), ("task-value", "value"),
        ))
        if not goal_compatible:
            continue
        mapped_task = False
        for rule in mapped:
            if key != tuple(normalized(rule[k]) for k in ("procedure", "task_object", "task_value")):
                continue
            mapped_task = True
            for spec in rule.get("human_events", []):
                default_lookback = 10 if rule.get("kind", "").startswith("control") else 0
                lookback = float(spec.get("anticipation_window_s", rule.get("anticipation_window_s", default_lookback)))
                grace = float(spec.get("post_transition_grace_s", 0.25))
                for event in control_events[bisect_left(times, start - lookback):bisect_left(times, end + grace)]:
                    if matches_event(event, spec):
                        label = f'{event["agent"]} / {event["source"]} = {event["value"]}'
                        result[(event["time"], label)] = {
                            "time": event["time"], "kind": "mapped control", "label": label,
                            "context": f'{rule["id"]} · {task_label}',
                        }
        if mapped_task or use_task_hint:
            result[(start, task_label)] = {"time": start, "kind": "task onset", "label": task_label, "context": ""}
    return sorted(result.values(), key=lambda row: (row["kind"] != "mapped control", row["time"]))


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
        self.actions = {a["id"]: a for a in parse_actions(lisp)}
        self.scenarios = discover_scenarios(hitls)
        self.rules = json.loads((ROOT / "model_validation/action_latency_mapping.json").read_text())["rules"]
        self.cockpit_agents = frozenset(
            {"Aircraft", "PanelListener", "Shared Interface"}
            | {event["agent"] for rule in self.rules for event in rule.get("human_events", [])}
        )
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
            return [dict(row) for row in rows]

    def summary(self, rows: list[dict]) -> list[dict]:
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["action"]].append(row["duration_s"])
        return [action | {
            "n": len(values), "mean_s": statistics.mean(values) if values else None,
            "sd_s": statistics.stdev(values) if len(values) > 1 else None,
        } for key, action in self.actions.items() for values in [grouped[key]]]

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
            cursor = connection.execute(
                """UPDATE measurements SET action=?,scenario=?,start_frame=?,end_frame=?,
                start_s=?,end_s=?,anchor_csv_s=?,anchor_label=?,offset_s=?,note=?,video_name=?
                WHERE id=? AND action=? AND scenario=?""", (*fields, data["id"], action, scenario))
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
            cursor = connection.execute(
                "UPDATE manual_durations SET duration_s=?, note=? WHERE id=? AND action=?",
                (duration, note, data["id"], action),
            )
            if cursor.rowcount != 1:
                raise ValueError("This manual duration no longer exists for the selected action.")
            return data["id"]

    def delete_measurement(self, data: dict) -> int:
        if not isinstance(data, dict) or type(data.get("id")) is not int:
            raise ValueError("Expected a saved measurement ID.")
        statement = {
            "video": "DELETE FROM measurements WHERE id=? AND action=?",
            "manual": "DELETE FROM manual_durations WHERE id=? AND action=?",
        }.get(data.get("entry_type"))
        if statement is None:
            raise ValueError("Unknown measurement type.")
        with self.connect() as connection:
            cursor = connection.execute(statement, (data["id"], data["action"]))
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
                    "action": row["id"], "production": row["production"], "lisp_line": row["line"],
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
                    self.json({"cues": hits[:200], "total": len(hits)})
                else:
                    cues = candidates(action, project.rules, states, events)
                    self.json({"cues": cues, "total": len(cues)})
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
