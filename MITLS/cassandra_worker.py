#!/usr/bin/env python3
"""Short-lived Cassandra worker for the persistent Ingescape agent.

Cassandra native/libev activity is kept in this process. If the driver crashes,
``main.py`` receives a non-zero child status instead of losing the long-running
Ingescape agent.
"""

import argparse
import csv
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from cassandra.cluster import Cluster
from cassandra.io.libevreactor import LibevConnection
from cassandra.util import datetime_from_uuid1

from convert_cassandra_to_team_analyzer import (
    convert_cassandra_export_to_team_analyzer_format,
)


CASSANDRA_HOST = "127.0.0.1"
CASSANDRA_PORT = 9042
CASSANDRA_KEYSPACE = "ingescape"
RUN_READY_TIMEOUT_S = 15
RUN_READY_POLL_S = 1


def connect():
    """Return a connected cluster and session using the libev reactor."""
    print(f"Connecting to Cassandra at {CASSANDRA_HOST}:{CASSANDRA_PORT}...")
    cluster = Cluster(
        [CASSANDRA_HOST],
        port=CASSANDRA_PORT,
        connection_class=LibevConnection,
    )
    session = cluster.connect(CASSANDRA_KEYSPACE)
    print("✓ Connected to Cassandra\n")
    return cluster, session


def completed_run(rows):
    """Return the newest run only if its end signal has been recorded."""
    active_start = None
    completed = None
    for index, row in enumerate(rows):
        if (
            row.agent == "Cognitive_Model"
            and row.source == "start"
            and row.value == b"\x01"
        ):
            active_start = index
        elif (
            active_start is not None
            and row.agent == "TARS Agent"
            and row.source == "end_signal"
        ):
            completed = (active_start, index)
            active_start = None
    if active_start is not None or completed is None:
        return None
    start_index, end_index = completed
    return rows[start_index : end_index + 1]


def latest_recording(session):
    """Read the newest recording, including one with no events yet."""
    records = session.execute(
        "SELECT id, name, tag, start_date, start_time, duration_us FROM record",
        timeout=60,
    )
    return max(records, key=lambda record: record.id.time, default=None)


def wait_for_latest_run(session):
    """Wait for Cassandra to persist the run markers for the current recording."""
    deadline = time.monotonic() + RUN_READY_TIMEOUT_S
    announced_record = None
    while True:
        record = latest_recording(session)
        if record is not None:
            name = record.name or str(record.id)
            partitions = session.execute(
                "SELECT DISTINCT record_id, bucket_id FROM event", timeout=60
            )
            buckets = sorted(
                partition.bucket_id for partition in partitions
                if partition.record_id == record.id
            )
            rows = []
            for bucket in buckets:
                rows.extend(session.execute(
                    "SELECT * FROM event WHERE record_id=%s AND bucket_id=%s",
                    (record.id, bucket),
                    timeout=60,
                ))
            rows.sort(key=lambda row: (row.time_us, row.id.time))
            run = completed_run(rows)
            if run:
                return record, run, len(buckets)
            if record.id != announced_record:
                print(f"Waiting for the latest run in '{name}' to reach Cassandra.")
                announced_record = record.id

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if record is None:
                raise RuntimeError("No Cassandra recording found.")
            raise RuntimeError(
                f"The latest run in '{name}' ({record.id}) has no recorded "
                "Cognitive_Model/start=true and TARS Agent/end_signal pair. "
                "Trigger analysis again after Cassandra has recorded the run."
            )
        time.sleep(min(RUN_READY_POLL_S, remaining))


def fetch_latest_run(base_dir, run_number):
    """Export and convert the latest run from the current Cassandra recording."""
    raw_export_path = base_dir / "cassandra_event_export.csv"
    converted_path = base_dir / "team-analyzer" / "cassandra_converted.csv"
    cluster = session = None

    try:
        cluster, session = connect()
        table = cluster.metadata.keyspaces[CASSANDRA_KEYSPACE].tables["event"]
        columns = list(table.columns.keys())
        is_bucketed_schema = {"record_id", "bucket_id", "time_us"} <= set(columns)
        metadata = None
        run_rows = None

        if is_bucketed_schema:
            print("Detected bucketed Cassandra recorder schema.")
            record, run_rows, bucket_count = wait_for_latest_run(session)
            recording_name = record.name or str(record.id)
            metadata = {
                "condition_name": recording_name,
                "recording_id": str(record.id),
                "tag": record.tag,
                "start_date": str(record.start_date),
                "start_time": str(record.start_time),
                "duration_us": record.duration_us,
            }
            print(f"✓ Selected recording: {record.id}")
            print(f"  Condition name: {recording_name}")
            print(f"  Recording started: {datetime_from_uuid1(record.id)} UTC")
            print(f"  Buckets scanned: {bucket_count}")
            print(
                f"  Run interval: {run_rows[0].time_us / 1_000_000:.3f}s"
                f" to {run_rows[-1].time_us / 1_000_000:.3f}s"
            )
        else:
            print("Detected legacy Cassandra recorder schema.")
            rows = list(session.execute("SELECT * FROM event LIMIT 100000", timeout=60))

            def legacy_timestamp(row):
                time_str = str(row.time)
                if "." in time_str:
                    whole, fraction = time_str.split(".", 1)
                    time_str = f"{whole}.{fraction[:6]}"
                return datetime.strptime(
                    f"{row.date} {time_str}", "%Y-%m-%d %H:%M:%S.%f"
                )

            rows.sort(key=legacy_timestamp)
            run_rows = completed_run(rows)
            if run_rows:
                metadata = {
                    "condition_name": str(run_number),
                    "recording_id": "",
                    "tag": "",
                    "start_date": str(run_rows[0].date),
                    "start_time": str(run_rows[0].time),
                    "duration_us": None,
                }

        if not run_rows:
            raise RuntimeError(
                "No completed run found between Cognitive_Model/start=true "
                "and TARS Agent/end_signal"
            )

        print(f"\n✓ Extracted {len(run_rows)} rows for this run\n")
        print(f"Saving raw export to: {raw_export_path}")
        with raw_export_path.open("w", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile, delimiter=";")
            writer.writerow(columns)
            for row in run_rows:
                writer.writerow([getattr(row, column) for column in columns])
        print(f"✓ Saved {len(run_rows)} rows to {raw_export_path}\n")

        print("Converting to team-analyzer format...")
        convert_cassandra_export_to_team_analyzer_format(
            raw_export_path, converted_path
        )
        return {
            "ok": True,
            "csv_path": str(converted_path),
            "metadata": metadata,
        }
    finally:
        if session is not None:
            session.shutdown()
        if cluster is not None:
            cluster.shutdown()


def clear_database():
    """Clear and verify the Cassandra event table."""
    cluster = session = None
    try:
        cluster, session = connect()
        session.execute("TRUNCATE event")
        row_count = session.execute("SELECT COUNT(*) FROM event").one()[0]
        if row_count:
            raise RuntimeError(f"event still contains {row_count} rows after TRUNCATE")
        print("✓ Successfully cleared the Cassandra event table")
        return {"ok": True, "row_count": row_count}
    finally:
        if session is not None:
            session.shutdown()
        if cluster is not None:
            cluster.shutdown()


def active_condition(run_number):
    """Return the condition of the same current recording used for extraction."""
    cluster = session = None
    try:
        cluster, session = connect()
        if "record" not in cluster.metadata.keyspaces[CASSANDRA_KEYSPACE].tables:
            return {"ok": True, "condition_name": run_number}
        record = latest_recording(session)
        condition_name = (record.name or str(record.id)) if record is not None else None
        return {"ok": True, "condition_name": condition_name}
    finally:
        if session is not None:
            session.shutdown()
        if cluster is not None:
            cluster.shutdown()


def write_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "condition", "clear"))
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--result-file", type=Path, required=True)
    parser.add_argument("--run-number", default="run")
    args = parser.parse_args()

    try:
        if args.action == "fetch":
            result = fetch_latest_run(args.base_dir.resolve(), args.run_number)
        elif args.action == "condition":
            result = active_condition(args.run_number)
        else:
            result = clear_database()
    except Exception as exc:
        traceback.print_exc()
        result = {"ok": False, "error": str(exc)}
        write_result(args.result_file, result)
        return 1

    write_result(args.result_file, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
