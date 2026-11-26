#!/usr/bin/env python3
"""
Convert Cassandra event export to team-analyzer compatible format.

This script transforms the programmatically retrieved Cassandra CSV data
into the format expected by team-analyzer.py (matching manually exported format).
"""

import csv
import ast
import struct
import uuid
from datetime import datetime
from pathlib import Path


def decode_blob_value(blob_str, value_type):
    """
    Decode Cassandra blob value based on type.
    
    Blob values are stored as Python byte strings like: b'\\x9a\\x99...'
    Need to decode based on the event type.
    """
    if not blob_str or blob_str == '':
        return ''
    
    try:
        parsed = ast.literal_eval(blob_str)
        blob_bytes = parsed if isinstance(parsed, bytes) else str(parsed).encode('utf-8')
    except (SyntaxError, ValueError):
        blob_bytes = blob_str.encode('utf-8')

    # Ingescape value types used by the current recorder:
    # 1=integer, 2=double, 3=string, 4=boolean, 5=impulsion.
    try:
        if value_type == '2':
            if len(blob_bytes) == 8:
                double_val = struct.unpack('<d', blob_bytes)[0]
                return f"{double_val:.6f}"

        elif value_type == '1':
            if len(blob_bytes) == 4:
                int_val = struct.unpack('<i', blob_bytes)[0]
                return str(int_val)

        elif value_type == '4':
            if len(blob_bytes) > 0:
                bool_val = struct.unpack('<?', blob_bytes[:1])[0]
                return 'true' if bool_val else 'false'

        if value_type == '5' and not blob_bytes:
            return ''

        return blob_bytes.decode('utf-8', errors='replace')
    except Exception as e:
        print(f"Warning: Could not decode blob for type {value_type}: {e}")
        return blob_str


def timeuuid_to_unix_seconds(value):
    """Return the Unix timestamp encoded by a version-1 UUID."""
    uuid_value = uuid.UUID(str(value))
    return (uuid_value.time - 0x01B21DD213814000) / 10_000_000

def convert_cassandra_export_to_team_analyzer_format(
    cassandra_csv_path,
    output_csv_path
):
    """
    Convert Cassandra event export format to team-analyzer format.
    
    Cassandra format:
        agent;date;id;igs_timestamp;record_id;source;time;type;value
        TARS Agent;2026-02-03;uuid;timestamp;record_id;current_state;02:44:10;type;b'{"data":"..."}'
    
    Team-analyzer format:
        uuid;timestamp;agent;source;type;igs_timestamp;value
        uuid;1770104650.613;TARS Agent;current_state;type;;{"data":"..."}
    """
    print(f"Converting: {cassandra_csv_path}")
    print(f"Output: {output_csv_path}\n")
    
    converted_rows = []
    
    with open(cassandra_csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter=';')
        
        fieldnames = set(reader.fieldnames or [])
        is_bucketed_schema = {'record_id', 'bucket_id', 'time_us'} <= fieldnames

        for row in reader:
            if is_bucketed_schema:
                recording_start = timeuuid_to_unix_seconds(row['record_id'])
                unix_timestamp = recording_start + int(row['time_us']) / 1_000_000
            else:
                date_str = row['date']
                time_str = row['time']
                if '.' in time_str:
                    time_parts = time_str.split('.')
                    time_str = f"{time_parts[0]}.{time_parts[1][:6]}"
                datetime_str = f"{date_str} {time_str}"
                dt = datetime.strptime(datetime_str, '%Y-%m-%d %H:%M:%S.%f')
                unix_timestamp = dt.timestamp()
            
            # Decode blob value based on type
            value = decode_blob_value(row['value'], row['type'])
            
            # Create converted row in team-analyzer format
            converted_row = {
                'uuid': row['id'],
                'timestamp': f"{unix_timestamp:.3f}",
                'agent': row['agent'],
                'source': row['source'],
                'type': row['type'],
                'igs_timestamp': row.get('igs_timestamp', ''),
                'value': value
            }
            
            converted_rows.append(converted_row)
    
    # Write converted data
    with open(output_csv_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['uuid', 'timestamp', 'agent', 'source', 'type', 'igs_timestamp', 'value']
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=';')
        
        writer.writeheader()
        writer.writerows(converted_rows)
    
    print(f"✓ Converted {len(converted_rows)} rows")
    print(f"✓ Output saved to: {output_csv_path}")
    
    return output_csv_path


if __name__ == "__main__":
    BASE_DIR = Path(__file__).parent.absolute()
    
    cassandra_export = BASE_DIR / "cassandra_event_export.csv"
    team_analyzer_format = BASE_DIR / "team-analyzer" / "cassandra_converted.csv"
    
    if cassandra_export.exists():
        convert_cassandra_export_to_team_analyzer_format(
            cassandra_export,
            team_analyzer_format
        )
    else:
        print(f"❌ Cassandra export not found: {cassandra_export}")
        print("Run fetch_cassandra_data.py first to export from Cassandra")
