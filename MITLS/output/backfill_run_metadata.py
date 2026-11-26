#!/usr/bin/env python3
"""Backfill condition metadata for legacy analyzed runs from Cassandra records."""

import csv
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import eventlet
eventlet.monkey_patch()

from cassandra.cluster import Cluster
from cassandra.io.eventletreactor import EventletConnection
from cassandra.util import datetime_from_uuid1


OUTPUT_DIR = Path(__file__).resolve().parent


def first_event_time(csv_path):
    with csv_path.open(encoding='utf-8') as stream:
        reader = csv.reader(stream, delimiter=';')
        next(reader, None)
        for row in reader:
            if row:
                try:
                    return datetime_from_uuid1(uuid.UUID(row[0])).replace(tzinfo=timezone.utc)
                except (ValueError, TypeError):
                    continue
    return None


def main():
    cluster = Cluster(
        ['127.0.0.1'], port=9042, connection_class=EventletConnection
    )
    try:
        session = cluster.connect('ingescape')
        records = list(session.execute(
            'SELECT id, name, tag, start_date, start_time, duration_us FROM record'
        ))
        records = sorted(records, key=lambda row: row.id.time)
        starts = [datetime_from_uuid1(row.id).replace(tzinfo=timezone.utc)
                  for row in records]

        updated = 0
        for run_folder in sorted(OUTPUT_DIR.glob('run_*_results_*')):
            metadata_path = run_folder / 'run_metadata.json'
            csv_path = run_folder / 'team-analyzer' / 'cassandra_converted.csv'
            if metadata_path.exists() or not csv_path.exists():
                continue
            event_time = first_event_time(csv_path)
            if event_time is None:
                continue
            candidates = [index for index, start in enumerate(starts)
                          if start <= event_time]
            if not candidates:
                continue
            record = records[candidates[-1]]
            metadata = {
                'condition_name': record.name or str(record.id),
                'recording_id': str(record.id),
                'tag': record.tag or '',
                'start_date': str(record.start_date),
                'start_time': str(record.start_time),
                'duration_us': record.duration_us,
                'metadata_backfilled_at': datetime.now().isoformat(timespec='seconds'),
            }
            metadata_path.write_text(
                json.dumps(metadata, indent=2) + '\n', encoding='utf-8'
            )
            print(f"{run_folder.name}: {metadata['condition_name']}")
            updated += 1
        print(f'Backfilled {updated} run metadata files.')
    finally:
        cluster.shutdown()


if __name__ == '__main__':
    main()
