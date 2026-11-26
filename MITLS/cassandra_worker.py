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
    """Return the most recent completed run contained in ordered rows."""
    active_start = None
    completed = []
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
            completed.append((active_start, index))
            active_start = None
    if not completed:
        return None
    start_index, end_index = completed[-1]
    return rows[start_index : end_index + 1]


def fetch_latest_run(base_dir, run_number):
    """Export and convert the newest completed Cassandra recording."""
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
            partitions = list(
                session.execute(
                    "SELECT DISTINCT record_id, bucket_id FROM event", timeout=60
                )
            )
            recordings = {}
            for partition in partitions:
                recordings.setdefault(partition.record_id, []).append(
                    partition.bucket_id
                )

            for record_id in sorted(
                recordings, key=lambda value: value.time, reverse=True
            ):
                recording_rows = []
                for bucket_id in sorted(recordings[record_id]):
                    recording_rows.extend(
                        session.execute(
                            "SELECT * FROM event WHERE record_id=%s AND bucket_id=%s",
                            (record_id, bucket_id),
                            timeout=60,
                        )
                    )
                recording_rows.sort(key=lambda row: (row.time_us, row.id.time))
                candidate = completed_run(recording_rows)
                if not candidate:
                    continue

                run_rows = candidate
                record = session.execute(
                    "SELECT name, tag, start_date, start_time, duration_us "
                    "FROM record WHERE id=%s",
                    (record_id,),
                ).one()
                recording_name = record.name if record and record.name else str(record_id)
                metadata = {
                    "condition_name": recording_name,
                    "recording_id": str(record_id),
                    "tag": record.tag if record else "",
                    "start_date": str(record.start_date) if record else "",
                    "start_time": str(record.start_time) if record else "",
                    "duration_us": record.duration_us if record else None,
                }
                print(f"✓ Selected recording: {record_id}")
                print(f"  Condition name: {recording_name}")
                print(f"  Recording started: {datetime_from_uuid1(record_id)} UTC")
                print(f"  Buckets scanned: {len(recordings[record_id])}")
                print(
                    f"  Run interval: {candidate[0].time_us / 1_000_000:.3f}s"
                    f" to {candidate[-1].time_us / 1_000_000:.3f}s"
                )
                break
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


def active_condition():
    """Return the name of the newest named Cassandra recording."""
    cluster = session = None
    try:
        cluster, session = connect()
        records = list(session.execute("SELECT id, name FROM record"))
        named = [record for record in records if record.name]
        condition_name = (
            max(named, key=lambda record: record.id.time).name if named else None
        )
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
            result = active_condition()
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
