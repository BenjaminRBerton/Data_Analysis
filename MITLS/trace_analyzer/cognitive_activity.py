"""Attribute traced ACT-R procedural time to task execution, coordination, or background scanning."""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

# ACT-R prints simulation time in seconds. Use integer microseconds for sums.
TRACE_EVENT = re.compile(r"^\s*(\d+(?:\.\d+)?)\s+(PROCEDURAL|GOAL)\s+(\S+)(?:\s+(\S+))?(?:\s+(\S+))?")
SITUATIONS = ("pfd", "nd", "eicas", "central-console", "outside-window")
SITUATION_REQUESTS = {f"request-{name}-situation": name for name in SITUATIONS}
SITUATION_REQUESTS.update(dict.fromkeys((
    "t-e-form-eicas-status-representation",
    "t-e-start-alarm-announce-visually-attend-eicas",
    "t-e-start-cas-check-clear-takeoff",
), "eicas"))
SEEV_ENTRIES = {f"x-3-form-{name}-aoi-representation": name for name in SITUATIONS}
SEEV_PRODUCTIONS = {
    "get-where-should-i-look-next", "attend-to-next-aoi",
    "encode-aoi-information", "attending-aoi-imaginal-empty",
}
ACTIVITIES = ("task_execution", "coordination", "background_scan", "unclassified")
PRODUCTION_COLUMNS = (
    "selected_s", "fired_s", "duration_s", "production", "activity",
    "attribution", "goal2_id", "goal2_origin", "goal2_entry", "goal2_worker_kind",
)
SUMMARY_COLUMNS = ("activity", "production_count", "procedural_s", "share_of_procedural_pct")
WORKER_COLUMNS = (
    "goal2_id", "worker_origin", "entry_production", "opened_s", "closed_s", "closure",
    "elapsed_s", *[f"{activity}_procedural_s" for activity in ACTIVITIES], "worker_kind",
)
ORIGIN_COLUMNS = (
    "worker_kind", "worker_origin", "episode_count",
    *[f"{activity}_procedural_s" for activity in ACTIVITIES],
)


@dataclass
class Selection:
    name: str
    selected: int
    fired: int | None = None
    touches_goal2: bool = False
    clears_goal2: bool = False
    new_goal2: str = ""


@dataclass
class Worker:
    identifier: str
    origin: str
    entry: str
    opened: int
    kind: str
    closed: int | None = None
    closure: str = "trace_end"


def opened_context(name: str) -> tuple[str, str]:
    if name in SITUATION_REQUESTS:
        return "task_execution", SITUATION_REQUESTS[name]
    if name in SEEV_ENTRIES:
        return "background_scan", SEEV_ENTRIES[name]
    if name in {"request-tars-input", "t-i-request-tars-input"}:
        return "coordination", "tars-input"
    if name.startswith("t-e-"):
        return "task_execution", "unknown"
    if name.startswith("t-i-"):
        return "coordination", "unknown"
    return "unclassified", "unknown"


def production_activity(selection: Selection, worker: Worker | None) -> tuple[str, str]:
    name = selection.name
    if name.startswith("t-e-"):
        return "task_execution", "t-e tag"
    if name.startswith("t-i-"):
        return "coordination", "t-i tag"
    if selection.new_goal2 and worker:
        return worker.origin, "goal-2 entry"
    if selection.touches_goal2 and worker:
        return worker.origin, "goal-2 context"
    if name in SEEV_PRODUCTIONS:
        return "background_scan", "SEEV attention loop"
    return "unclassified", "no explicit tag or known worker context"


def selections(trace: Path):
    """Pair selection with a matching fire and collect evidence from its trace block."""
    current = None
    with trace.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            match = TRACE_EVENT.match(line)
            if not match:
                continue
            timestamp, module, event, target, chunk = match.groups()
            if module == "PROCEDURAL" and event == "PRODUCTION-SELECTED" and target:
                if current is not None:
                    yield current
                current = Selection(target, round(float(timestamp) * 1_000_000))
            elif current is not None:
                if module == "PROCEDURAL" and event == "PRODUCTION-FIRED" and target == current.name:
                    current.fired = round(float(timestamp) * 1_000_000)
                elif target == "GOAL-2":
                    if event in {"BUFFER-READ-ACTION", "MOD-BUFFER-CHUNK", "CLEAR-BUFFER"}:
                        current.touches_goal2 = True
                    if event == "CLEAR-BUFFER" and current.fired is not None:
                        current.clears_goal2 = True
                    elif module == "GOAL" and event == "SET-BUFFER-CHUNK" and current.fired is not None:
                        current.new_goal2 = chunk or ""
        if current is not None:
            yield current


def seconds(microseconds: int) -> float:
    return microseconds / 1_000_000


def analyze(trace: Path) -> tuple[list[dict], list[dict], list[dict], int]:
    events, workers = [], []
    worker = None
    worker_totals = defaultdict(Counter)
    durations, counts = Counter(), Counter()
    skipped = 0
    last_fire = -1

    for selection in selections(trace):
        fired = selection.fired
        if fired is None or fired < selection.selected or selection.selected < last_fire:
            skipped += 1
            continue
        last_fire = fired
        if selection.new_goal2:
            if worker is not None:
                worker.closed, worker.closure = fired, "replaced"
            origin, kind = opened_context(selection.name)
            worker = Worker(selection.new_goal2, origin, selection.name, fired, kind)
            workers.append(worker)
        context = worker if selection.touches_goal2 or selection.new_goal2 else None
        activity, evidence = production_activity(selection, context)
        duration = fired - selection.selected
        durations[activity] += duration
        counts[activity] += 1
        if context:
            worker_totals[context.identifier, context.opened][activity] += duration
        events.append({
            "selected_s": seconds(selection.selected), "fired_s": seconds(fired),
            "duration_s": seconds(duration), "production": selection.name,
            "activity": activity, "attribution": evidence,
            "goal2_id": context.identifier if context else "",
            "goal2_origin": context.origin if context else "",
            "goal2_entry": context.entry if context else "",
            "goal2_worker_kind": context.kind if context else "",
        })
        # An entry ordinarily clears GOAL-2 immediately before creating its new chunk.
        if selection.clears_goal2 and not selection.new_goal2 and worker is not None:
            worker.closed, worker.closure = fired, "cleared"
            worker = None

    total = sum(durations.values())
    summary = [{
        "activity": activity, "production_count": counts[activity],
        "procedural_s": seconds(durations[activity]),
        "share_of_procedural_pct": round(100 * durations[activity] / total, 6) if total else 0,
    } for activity in ACTIVITIES]
    episodes = []
    for episode in workers:
        totals = worker_totals[episode.identifier, episode.opened]
        episodes.append({
            "goal2_id": episode.identifier, "worker_origin": episode.origin,
            "entry_production": episode.entry, "opened_s": seconds(episode.opened),
            "closed_s": seconds(episode.closed) if episode.closed is not None else "",
            "closure": episode.closure,
            "elapsed_s": seconds(episode.closed - episode.opened) if episode.closed is not None else "",
            **{f"{activity}_procedural_s": seconds(totals[activity]) for activity in ACTIVITIES},
            "worker_kind": episode.kind,
        })
    return events, summary, episodes, skipped


def situation_summary(episodes: list[dict]) -> list[dict]:
    """Compare both entry paths side by side for every shared situation family."""
    grouped = defaultdict(list)
    for episode in episodes:
        grouped[episode["worker_kind"], episode["worker_origin"]].append(episode)
    rows = []
    for kind in SITUATIONS:
        for origin in ("task_execution", "background_scan"):
            group = grouped[kind, origin]
            rows.append({
                "worker_kind": kind, "worker_origin": origin, "episode_count": len(group),
                **{column: round(sum(episode[column] for episode in group), 6)
                   for column in ORIGIN_COLUMNS[3:]},
            })
    return rows


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Path to the run's trace.txt")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the trace directory")
    args = parser.parse_args()
    output = args.output_dir or args.trace.parent
    events, summary, episodes, skipped = analyze(args.trace)
    if not events:
        parser.error("The trace contains no matched production selection/fire events.")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cognitive_production_activity.csv", PRODUCTION_COLUMNS, events)
    write_csv(output / "cognitive_activity_summary.csv", SUMMARY_COLUMNS, summary)
    write_csv(output / "cognitive_situation_workers.csv", WORKER_COLUMNS, episodes)
    write_csv(output / "cognitive_situation_summary.csv", ORIGIN_COLUMNS, situation_summary(episodes))
    for row in summary:
        print(f"{row['activity']}: {row['procedural_s']:.3f} s ({row['production_count']} productions)")
    print(f"Skipped {skipped} unmatched or invalid selections. CSVs: {output}")


if __name__ == "__main__":
    main()
