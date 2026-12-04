#!/usr/bin/env python3
"""
Main script to process flight simulation data analysis.

This script:
1. Copies data files from the QN-ACTR-XPlane results directory
2. Runs eye movement analysis
3. Runs trace analysis
4. Runs mental workload analysis

All plots are generated in their respective subdirectories.
"""

import os
import shutil
import signal
import subprocess
import sys
import json
import re
import argparse
import tempfile
from pathlib import Path
from datetime import datetime
import time

if sys.version_info[:2] != (3, 13):
    raise SystemExit(
        f"MITLS requires Python 3.13; current interpreter is "
        f"{sys.version_info.major}.{sys.version_info.minor}. "
        "Recreate .venv with Python 3.13 before launching the agent."
    )

# Make the workspace root importable when this file is launched directly
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from MITLS.echo import *

RUN_NUMBER = ""
RUN_NUMBER_EXPLICIT = False
analysis_number = 0
current_recording_metadata = None

class TeeOutput:
    """Redirect output to both console and log file"""
    def __init__(self, log_file, original_stream):
        self.log_file = log_file
        self.original_stream = original_stream
    
    def write(self, message):
        self.original_stream.write(message)
        self.original_stream.flush()
        self.log_file.write(message)
        self.log_file.flush()
    
    def flush(self):
        self.original_stream.flush()
        self.log_file.flush()

Ingescape_Agent = True
port = 5670
agent_name = "Data Analysis"
device = "wlp0s20f3"
verbose = False
is_interrupted = False

# Setup logging to file
BASE_DIR = Path(__file__).parent.absolute()
LOG_FILE = BASE_DIR / "main_output.log"
log_file_handle = open(LOG_FILE, 'a', encoding='utf-8')
sys.stdout = TeeOutput(log_file_handle, sys.stdout)
sys.stderr = TeeOutput(log_file_handle, sys.stderr)

def signal_handler(signal_received, frame):
    global is_interrupted
    print("\n", signal.strsignal(signal_received), sep="")
    is_interrupted = True
    try:
        app.destroy()
    except Exception:
        pass

# inputs
def impulsion_input_callback(io_type, name, value_type, value, my_data):
    global analysis_number
    igs.info(f"Input {name} written")
    if name == "launch_analysis":
        run_flight_simulation_analysis()
    if name == "aggregate_results":
        aggregate_daily_results()
    if name == "reset":
        analysis_number = 0
        igs.output_set_int("counter", 0)
    if name == "add":
        igs.output_set_int("counter", igs.output_int("counter") + 1)

    # Update the label for impulsion
    
igs.agent_set_name(agent_name)
igs.definition_set_version("1.0")
igs.log_set_console(verbose)
igs.log_set_file(True, None)
igs.log_set_stream(verbose)
igs.set_command_line(sys.executable + " " + " ".join(sys.argv))

agent = Echo()

igs.input_create("reset", igs.IMPULSION_T, None)
igs.input_create("launch_analysis", igs.IMPULSION_T, None)
igs.input_create("aggregate_results", igs.IMPULSION_T, None)
igs.input_create("add", igs.IMPULSION_T, None)
igs.output_create("analysis_complete", igs.IMPULSION_T, None)
igs.output_create("aggregation_complete", igs.IMPULSION_T, None)
igs.output_create("counter", igs.INTEGER_T, 0)

igs.observe_input("reset", impulsion_input_callback, agent)
igs.observe_input("launch_analysis", impulsion_input_callback, agent)
igs.observe_input("aggregate_results", impulsion_input_callback, agent)
igs.observe_input("add", impulsion_input_callback, agent)

igs.log_set_console(True)
igs.log_set_console_level(igs.LOG_INFO)

igs.start_with_device(device, port)

signal.signal(signal.SIGINT, signal_handler)

# Source directory with the data files
SOURCE_DIR = "/home/cavok3/Desktop/DEV/QN-ACTR-XPlane 2022-03-06/out/production/QN workspace/HMI_1/Results"

# Data file mappings: (source_filename, destination_folder, destination_filename)
DATA_FILES = [
    ("results_eye_movement.txt", "eye_movement", "results_eye_movement.txt"),
    ("trace.txt", "trace_analyzer", "trace.txt"),
    ("results_mental_workload.txt", "workload_analyzer", "results_mental_workload.txt"),
]

# Analysis scripts to run (in order)
ANALYSIS_SCRIPTS = [
    ("eye_movement/eye-movement-analyzer.py", "Eye Movement Analysis"),
    ("trace_analyzer/trace-analyzer.py", "Trace Analysis"),
    ("workload_analyzer/workload_analyzer.py", "Mental Workload Analysis"),
    ("team-analyzer/team-analyzer.py", "Team Analysis"),
]


class TaskEvent:
    """Represents a task event from the TARS Agent state transitions"""
    def __init__(self, timestamp, task_object, value, csv_timestamp):
        self.timestamp = timestamp  # Time in trace.txt coordinates
        self.task_object = task_object
        self.value = value
        self.csv_timestamp = csv_timestamp  # Original CSV timestamp
    
    def __repr__(self):
        return f"TaskEvent({self.timestamp:.2f}s, {self.task_object}, {self.value})"


def parse_tars_tasks_from_csv(csv_filepath):
    """
    Parse TARS Agent task events from the CSV file.
    Returns list of TaskEvent objects with CSV timestamps.
    """
    events = []
    
    with open(csv_filepath, 'r', encoding='utf-8') as f:
        header = f.readline()  # Skip header
        
        for line in f:
            parts = line.strip().split(';')
            if len(parts) >= 7:
                agent = parts[2]
                source_type = parts[3]  # This is the event source (e.g., "current_state")
                timestamp_str = parts[1]
                value_str = parts[6]
                
                # Look for TARS Agent current_state events
                if agent == 'TARS Agent' and source_type == 'current_state':
                    try:
                        # The value_str is wrapped in quotes and has escaped quotes inside
                        # Remove outer quotes if present
                        if value_str.startswith('"') and value_str.endswith('"'):
                            value_str = value_str[1:-1]
                        
                        # Unescape double quotes
                        value_str = value_str.replace('""', '"')
                        
                        # Parse the JSON value
                        state_data = json.loads(value_str)
                        task_object = state_data.get('task_object', '')
                        task_value = state_data.get('value', '')
                        csv_timestamp = float(timestamp_str)
                        
                        # Skip IDLE and empty tasks
                        if task_object and task_object != 'Idle':
                            # Create TaskEvent with CSV timestamp (will sync later)
                            event = TaskEvent(csv_timestamp, task_object, task_value, csv_timestamp)
                            events.append(event)
                    except (json.JSONDecodeError, ValueError) as e:
                        # Silently skip problematic lines
                        continue
    
    return events


def find_first_audio_event_time(trace_filepath):
    """
    Find the timestamp of the first audio event in trace.txt.
    Returns the timestamp as a float.
    """
    with open(trace_filepath, 'r', encoding='utf-8') as f:
        for line in f:
            # Look for the first AUDIO SET-BUFFER-CHUNK event
            if 'AUDIO' in line and 'SET-BUFFER-CHUNK' in line:
                # Extract timestamp from the beginning of the line
                match = re.match(r'\s*([\d.]+)\s+AUDIO', line)
                if match:
                    return float(match.group(1))
    return None


def synchronize_task_events(task_events, trace_filepath):
    """
    Synchronize task events from CSV with trace.txt timeline.
    Maps the first task event to the first audio event.
    
    Args:
        task_events: List of TaskEvent objects with CSV timestamps
        trace_filepath: Path to trace.txt file
    
    Returns:
        List of TaskEvent objects with synchronized timestamps in trace.txt coordinates
    """
    if not task_events:
        return []
    
    # Find the first audio event time in trace.txt
    first_audio_time = find_first_audio_event_time(trace_filepath)
    
    if first_audio_time is None:
        print("⚠ Warning: Could not find first audio event in trace.txt")
        return task_events
    
    # Get the CSV timestamp of the first task
    first_task_csv_time = task_events[0].csv_timestamp
    
    # Calculate the time offset
    time_offset = first_audio_time - first_task_csv_time
    
    print(f"\nTime Synchronization:")
    print(f"  First task CSV time: {first_task_csv_time:.3f}")
    print(f"  First audio trace time: {first_audio_time:.3f}")
    print(f"  Time offset: {time_offset:.3f}s\n")
    
    # Create new TaskEvent objects with synchronized timestamps
    synchronized_events = []
    for event in task_events:
        sync_time = event.csv_timestamp + time_offset
        sync_event = TaskEvent(sync_time, event.task_object, event.value, event.csv_timestamp)
        synchronized_events.append(sync_event)
    
    return synchronized_events


def save_task_events_json(task_events, output_path):
    """
    Save task events to a JSON file that can be read by trace-analyzer.py
    """
    task_data = [
        {
            'timestamp': event.timestamp,
            'task_object': event.task_object,
            'value': event.value
        }
        for event in task_events
    ]
    
    with open(output_path, 'w') as f:
        json.dump(task_data, f, indent=2)
    
    print(f"Saved {len(task_events)} synchronized task events to {output_path}")


def _run_cassandra_worker(action, timeout=300):
    """Run one Cassandra operation outside the persistent Ingescape process."""
    worker = BASE_DIR / "cassandra_worker.py"
    if not worker.exists():
        print(f"❌ Cassandra worker not found: {worker}")
        return None

    with tempfile.TemporaryDirectory(prefix="mitls-cassandra-") as temp_dir:
        result_file = Path(temp_dir) / "result.json"
        command = [
            get_analysis_python(),
            str(worker),
            action,
            "--base-dir",
            str(BASE_DIR),
            "--result-file",
            str(result_file),
            "--run-number",
            str(RUN_NUMBER),
        ]
        try:
            result = subprocess.run(
                command,
                cwd=str(BASE_DIR),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            print(f"❌ Cassandra {action} worker timed out after {timeout} seconds")
            return None
        except Exception as exc:
            print(f"❌ Could not launch Cassandra {action} worker: {exc}")
            return None

        if result.stdout:
            print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
        if result.stderr:
            print(result.stderr, end="" if result.stderr.endswith("\n") else "\n")

        if result.returncode != 0:
            if result.returncode < 0:
                try:
                    reason = signal.strsignal(-result.returncode)
                except ValueError:
                    reason = f"signal {-result.returncode}"
                print(
                    f"❌ Cassandra {action} worker crashed ({reason}); "
                    "the Ingescape agent remains active"
                )
            else:
                print(
                    f"❌ Cassandra {action} worker failed with exit code "
                    f"{result.returncode}"
                )

        if not result_file.exists():
            return None
        try:
            payload = json.loads(result_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"❌ Invalid result from Cassandra {action} worker: {exc}")
            return None
        if not payload.get("ok"):
            if payload.get("error"):
                print(f"❌ Cassandra {action} failed: {payload['error']}")
            return None
        return payload


def clear_cassandra_database():
    """Clear Cassandra through an isolated worker process."""
    print_header("Clearing Cassandra Database")
    return _run_cassandra_worker("clear") is not None


def fetch_and_convert_cassandra_run():
    """Fetch the latest completed run through an isolated worker process."""
    global current_recording_metadata
    current_recording_metadata = None
    print_header("Fetching Latest Run from Cassandra")
    payload = _run_cassandra_worker("fetch")
    if payload is None:
        return None

    csv_path = payload.get("csv_path")
    if not csv_path or not Path(csv_path).is_file():
        print("❌ Cassandra worker did not produce the converted CSV")
        return None
    current_recording_metadata = payload.get("metadata")
    return csv_path


def print_header(message):
    """Print a formatted header message."""
    print(f"\n{'='*80}")
    print(f"  {message}")


def create_output_directory(output_dir):
    """Create timestamped output directory structure."""
    print_header("Creating Output Directory")
    
    # Create main output directory and subdirectories
    subdirs = ['eye_movement', 'team-analyzer', 'trace_analyzer', 'workload_analyzer']
    
    for subdir in subdirs:
        output_subdir = output_dir / subdir
        output_subdir.mkdir(parents=True, exist_ok=True)
    
    print(f"Output directory created: {output_dir}")
    print(f"Subdirectories: {', '.join(subdirs)}\n")
    
    return output_dir


def cleanup_old_plots():
    """Remove old plot files from analyzer directories before running new analyses."""
    print_header("STEP 2: Cleaning Up Old Plots")
    
    analyzer_dirs = ['eye_movement', 'trace_analyzer', 'workload_analyzer', 'team-analyzer']
    total_removed = 0
    
    for dir_name in analyzer_dirs:
        dir_path = BASE_DIR / dir_name
        if dir_path.exists():
            # Remove PNG and EPS files (but not background images)
            for ext in ['*.png', '*.eps']:
                for plot_file in dir_path.glob(ext):
                    if 'cockpit_picture' not in plot_file.name:
                        plot_file.unlink()
                        total_removed += 1
    
    if total_removed > 0:
        print(f"Removed {total_removed} old plot files from analyzer directories.\n")
    else:
        print("No old plot files found.\n")


def copy_data_files(cassandra_csv=None):
    """Copy data files from source directory to appropriate subdirectories."""
    print_header("STEP 3: Copying Data Files")
    
    source_path = Path(SOURCE_DIR)
    
    # Check if source directory exists
    if not source_path.exists():
        print(f"❌ ERROR: Source directory does not exist:")
        print(f"   {SOURCE_DIR}")
        print(f"\nPlease verify the path and try again.")
        sys.exit(1)
    
    print(f"Source directory: {SOURCE_DIR}\n")
    
    # Copy each data file
    success_count = 0
    copied_trace = None
    for source_file, dest_folder, dest_file in DATA_FILES:
        source_file_path = source_path / source_file
        dest_folder_path = BASE_DIR / dest_folder
        dest_file_path = dest_folder_path / dest_file
        
        # Create destination folder if it doesn't exist
        dest_folder_path.mkdir(parents=True, exist_ok=True)
        
        # Copy the file
        if source_file_path.exists():
            try:
                shutil.copy2(source_file_path, dest_file_path)
                if source_file == "trace.txt":
                    copied_trace = dest_file_path
                print(f"✓ Copied: {source_file}")
                print(f"  → {dest_folder}/{dest_file}")
                success_count += 1
            except Exception as e:
                print(f"❌ Error copying {source_file}: {e}")
        else:
            print(f"⚠ Warning: {source_file} not found in source directory")
    
    # Only accept the CSV returned by this run's Cassandra extraction. An old
    # file left in team-analyzer must never silently stand in for current data.
    if cassandra_csv and Path(cassandra_csv).exists():
        print("✓ Current Cassandra data ready for team analysis:")
        print(f"  → team-analyzer/{Path(cassandra_csv).name}")
        success_count += 1
    else:
        print("⚠ Warning: No current Cassandra CSV; team analysis will be skipped")
    
    print(f"\n{success_count}/{len(DATA_FILES) + 1} files ready for analysis.")
    
    if success_count == 0:
        print("\n❌ No files were copied. Aborting analysis.")
        sys.exit(1)
    
    return success_count == len(DATA_FILES) + 1, copied_trace


def get_analysis_python():
    """Return the project interpreter when available, else the current one."""
    candidates = [
        BASE_DIR / '.venv' / 'bin' / 'python',
        PROJECT_ROOT / '.venv' / 'bin' / 'python',
    ]
    return str(next((path for path in candidates if path.exists()), Path(sys.executable)))


def run_analysis_script(script_path, description, task_events_file=None, *, extra_args=()):
    """Run an analysis script and report results."""
    print_header(f"Running: {description}")
    
    script_full_path = BASE_DIR / script_path
    
    if not script_full_path.exists():
        print(f"❌ ERROR: Script not found: {script_path}")
        return False
    
    try:
        python_cmd = get_analysis_python()
        
        # Build command with optional task events file argument
        cmd = [python_cmd, str(script_full_path)]
        if task_events_file:
            cmd.append(task_events_file)
        cmd.extend(map(str, extra_args))
        
        # Run the script with a timeout
        result = subprocess.run(
            cmd,
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            timeout=120  # 2 minute timeout per script
        )
        
        # Print the output
        if result.stdout:
            print(result.stdout)
        
        if result.stderr:
            # Filter out matplotlib warnings
            stderr_lines = result.stderr.split('\n')
            filtered_stderr = [line for line in stderr_lines 
                             if 'UserWarning' not in line 
                             and 'FigureCanvasAgg is non-interactive' not in line
                             and line.strip()]
            if filtered_stderr:
                print("Warnings/Errors:")
                print('\n'.join(filtered_stderr))
        
        if result.returncode == 0:
            print(f"\n✓ {description} completed successfully!")
            return True
        else:
            print(f"\n❌ {description} failed with exit code {result.returncode}")
            return False
            
    except Exception as e:
        print(f"❌ Error running {description}: {e}")
        return False


def get_active_condition_name():
    """Return the active Cassandra recording name for aggregation."""
    payload = _run_cassandra_worker('condition', timeout=60)
    if payload and payload.get('condition_name'):
        return payload['condition_name']
    print("⚠ Could not read the active Cassandra recording name")
    return None


def aggregate_daily_results():
    """Aggregate the active condition's latest contiguous run block."""
    print_header("Aggregating Contiguous Same-Condition Analysis Results")

    aggregate_script = BASE_DIR / 'output' / 'aggregate.py'
    if not aggregate_script.exists():
        print(f"❌ Aggregation script not found: {aggregate_script}")
        return 1

    python_cmd = get_analysis_python()
    date_prefix = datetime.now().strftime('%Y_%m_%d')
    condition_name = get_active_condition_name()
    if condition_name is None:
        return 1
    cmd = [
        python_cmd,
        str(aggregate_script),
        '--date',
        date_prefix,
        '--condition-name',
        condition_name,
        '--contiguous-condition',
    ]

    print(f"Through date: {date_prefix.replace('_', '-')}")
    print(f"Condition: {condition_name}")
    print("Validating task sequence, recorded allocation, and duplicate recordings...")

    try:
        result = subprocess.run(
            cmd,
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        print("❌ Same-condition aggregation timed out after 10 minutes")
        return 1
    except Exception as exc:
        print(f"❌ Could not launch same-condition aggregation: {exc}")
        return 1

    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print("Aggregation warnings/errors:")
        print(result.stderr)

    if result.returncode == 0:
        print("✓ Contiguous same-condition results aggregated successfully")
        igs.output_set_impulsion("aggregation_complete")
    elif result.returncode == 2:
        print("⚠ Aggregation was not run because fewer than two valid, unique, "
              "allocation-compatible analyses were available")
    else:
        print(f"❌ Same-condition aggregation failed with exit code {result.returncode}")
    return result.returncode


def copy_results_to_output(output_dir):
    """Copy source data files and generated plots to output directory."""
    print_header("STEP 5: Copying Results to Output Directory")
    
    # Directories to process
    analysis_dirs = {
        'eye_movement': ['results_eye_movement.txt'],
        'trace_analyzer': ['trace.txt'],
        'workload_analyzer': ['results_mental_workload.txt'],
        'team-analyzer': []  # Will dynamically find CSV files
    }
    
    total_files_copied = 0
    
    for dir_name, source_files in analysis_dirs.items():
        source_dir = BASE_DIR / dir_name
        output_subdir = output_dir / dir_name
        
        if not source_dir.exists():
            continue
        
        # Check if any plots were generated (PNG or EPS files)
        png_files = [f for f in source_dir.glob('*.png') if 'cockpit_picture' not in f.name]
        eps_files = [f for f in source_dir.glob('*.eps')]
        has_plots = len(png_files) > 0 or len(eps_files) > 0
        
        # Skip copying if no plots were generated (no analysis results)
        has_cognitive_activity = (
            dir_name == "trace_analyzer"
            and (output_subdir / "cognitive_activity_summary.csv").is_file()
        )
        if not has_plots and not has_cognitive_activity:
            print(f"⊘ Skipping {dir_name}: No analysis results generated")
            continue
        
        # For team-analyzer, dynamically find all CSV files
        if dir_name == 'team-analyzer':
            csv_files = list(source_dir.glob('*.csv'))
            for csv_file in csv_files:
                shutil.copy2(csv_file, output_subdir / csv_file.name)
                print(f"✓ Copied source: {dir_name}/{csv_file.name}")
                total_files_copied += 1
        else:
            # Copy source data files
            for source_file in source_files:
                source_path = source_dir / source_file
                if source_path.exists():
                    shutil.copy2(source_path, output_subdir / source_file)
                    print(f"✓ Copied source: {dir_name}/{source_file}")
                    total_files_copied += 1
        
        # Copy all PNG and EPS files
        for plot_file in png_files:
            shutil.copy2(plot_file, output_subdir / plot_file.name)
            total_files_copied += 1
        
        for plot_file in eps_files:
            shutil.copy2(plot_file, output_subdir / plot_file.name)
            total_files_copied += 1
        
        # Count copied plots
        png_count = len(list(output_subdir.glob('*.png')))
        eps_count = len(list(output_subdir.glob('*.eps')))
        if png_count > 0 or eps_count > 0:
            print(f"  → {dir_name}: {png_count} PNG, {eps_count} EPS plots")
    
    print(f"\nTotal files copied to output: {total_files_copied}")
    print(f"Output location: {output_dir}\n")
    
    return total_files_copied


def sanitize_run_label(run_label):
    """Return a filesystem-safe label without obscuring the condition name."""
    safe_label = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(run_label)).strip('._')
    return safe_label or 'unlabelled'


def get_analysis_run_label():
    """Resolve the output label from an override or Cassandra recording name."""
    if RUN_NUMBER_EXPLICIT:
        return str(RUN_NUMBER)
    if current_recording_metadata and current_recording_metadata.get('condition_name'):
        return str(current_recording_metadata['condition_name'])
    return str(RUN_NUMBER)


def save_run_metadata(output_dir, run_label):
    """Persist the Cassandra recording identity with this analyzed run."""
    metadata = dict(current_recording_metadata or {})
    metadata.setdefault('condition_name', str(run_label))
    metadata.update({
        'run_label': str(run_label),
        'analysis_number': analysis_number,
        'analyzed_at': datetime.now().isoformat(timespec='seconds'),
    })
    metadata_path = Path(output_dir) / 'run_metadata.json'
    with metadata_path.open('w', encoding='utf-8') as stream:
        json.dump(metadata, stream, indent=2)
        stream.write('\n')
    print(f"✓ Saved run metadata: {metadata_path}")
    print(f"  Condition: {metadata['condition_name']}")
    return metadata_path


def run_all_analyses(cassandra_csv=None, *, cognitive_trace=None, output_dir=None):
    """Run all analysis scripts."""
    print_header("STEP 4: Running Analysis Scripts")
    
    # Parse and synchronize task events for trace analyzer
    task_events_file = None
    csv_path = Path(cassandra_csv) if cassandra_csv else None
    trace_path = BASE_DIR / "trace_analyzer" / "trace.txt"
    
    if csv_path and csv_path.exists() and trace_path.exists():
        print("Preparing task synchronization data...")
        print(f"  CSV file: {csv_path}")
        print(f"  Trace file: {trace_path}")
        
        # Parse tasks from CSV
        task_events = parse_tars_tasks_from_csv(csv_path)
        print(f"  Parsed {len(task_events)} task events from CSV")
        
        # Synchronize with trace.txt timeline
        if task_events:
            sync_events = synchronize_task_events(task_events, trace_path)
            
            # Save to temporary JSON file
            task_events_file = str(BASE_DIR / "task_events.json")
            save_task_events_json(sync_events, task_events_file)
        else:
            print("  No task events found in CSV")
    else:
        print("  CSV or trace file not found, skipping task synchronization")
    
    print()
    
    success_count = 0
    total_scripts = len(ANALYSIS_SCRIPTS) + int(cognitive_trace is not None and output_dir is not None)
    
    for script_path, description in ANALYSIS_SCRIPTS:
        if "team-analyzer" in script_path and not cassandra_csv:
            print_header(f"Skipping: {description}")
            print("No current Cassandra run was extracted; stale team data will not be used.")
            continue

        # Trace and workload plots both use the synchronized task annotations.
        if (("trace-analyzer" in script_path or "workload_analyzer" in script_path)
                and task_events_file):
            if run_analysis_script(script_path, description, task_events_file):
                success_count += 1
            else:
                print(f"\n⚠ Warning: {description} did not complete successfully.")
                print("Continuing with remaining analyses...\n")
        else:
            if run_analysis_script(script_path, description):
                success_count += 1
            else:
                print(f"\n⚠ Warning: {description} did not complete successfully.")
                print("Continuing with remaining analyses...\n")
    
    if cognitive_trace is not None and output_dir is not None:
        success_count += int(run_analysis_script(
            "trace_analyzer/cognitive_activity.py", "Cognitive Activity by Production",
            extra_args=(cognitive_trace, "--output-dir", output_dir / "trace_analyzer"),
        ))

    # Keep task_events.json persistent for standalone analyzer runs
    if task_events_file and Path(task_events_file).exists():
        print(f"\nTask events saved to: {task_events_file}")
    
    print_header(f"Analysis Complete: {success_count}/{total_scripts} successful")
    
    return success_count == total_scripts


def run_flight_simulation_analysis():
    """Main execution function."""
    global analysis_number
    # Create a fresh timestamp for this run. The output directory is resolved
    # after fetching Cassandra so its name reflects the recording condition.
    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    
    # Log separator and analysis info
    print("\n" + "="*80)
    print(f"ANALYSIS RUN #{analysis_number}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80 + "\n")
    
    print_header("Flight Simulation Data Analysis Pipeline")
    print(f"Analysis Number: {analysis_number}")
    print(f"Working directory: {BASE_DIR}")
    print(f"Timestamp: {timestamp}\n")
    
    # Step 0: DON'T clear Cassandra - analyze existing data!
    # IMPORTANT: Commenting this out to preserve data already in Cassandra
    # Uncomment only if you want to wait for NEW data collection after clearing
    # 
    # clear_success = clear_cassandra_database()
    # if not clear_success:
    #     print("\n⚠ Warning: Failed to clear Cassandra database. Data may contain old entries...")
    # 
    # # Wait a moment for the system to be ready for new data collection
    # print("Waiting for system to be ready for new data collection...")
    # time.sleep(2)
    # print("✓ Ready to collect new data\n")
    
    print("Skipping Cassandra clear - analyzing existing data in database\n")
    
    # Step 1: Fetch the latest run before naming its output directory.
    cassandra_csv = fetch_and_convert_cassandra_run()
    
    if not cassandra_csv:
        print("\n❌ Analysis stopped because the current Cassandra run could not be fetched.")
        return 1

    run_label = get_analysis_run_label()
    safe_run_label = sanitize_run_label(run_label)
    output_dir = (
        BASE_DIR
        / "output"
        / f"run_{safe_run_label}_results_{analysis_number}_{timestamp}"
    )
    print(f"Resolved run label: {run_label}")
    if safe_run_label != run_label:
        print(f"Filesystem-safe run label: {safe_run_label}")
    create_output_directory(output_dir)
    
    # Step 2: Clean up old plots
    cleanup_old_plots()
    
    # Step 3: Copy data files
    all_files_copied, cognitive_trace = copy_data_files(cassandra_csv)
    
    if not all_files_copied:
        print("\n⚠ Warning: Not all files were copied. Proceeding anyway...")
    
    # Step 4: Run analyses
    all_analyses_successful = run_all_analyses(
        cassandra_csv, cognitive_trace=cognitive_trace, output_dir=output_dir,
    )
    
    # Step 5: Copy results to output directory
    copy_results_to_output(output_dir)
    save_run_metadata(output_dir, run_label)
    
    # Final summary
    print_header("SUMMARY")
    
    # List generated plot files
    plot_dirs = ["eye_movement", "trace_analyzer", "workload_analyzer", "team-analyzer"]
    total_plots = 0
    
    print("Generated visualizations:\n")
    for plot_dir in plot_dirs:
        plot_path = BASE_DIR / plot_dir
        if plot_path.exists():
            png_files = list(plot_path.glob("*.png"))
            if png_files:
                print(f"{plot_dir}/:")
                for png_file in sorted(png_files):
                    if png_file.name != "cessna_mustang_cockpit_picture.png":  # Skip background image
                        print(f"  ✓ {png_file.name}")
                        total_plots += 1
                print()
    
    print(f"Total plots generated: {total_plots}")
    print(f"\nResults saved to: {output_dir}")
    
    if all_analyses_successful:
        print("\n🎉 All analyses completed successfully!")
        print(f"\nAnalysis #{analysis_number} completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*80 + "\n")
        igs.output_set_impulsion("analysis_complete")
        analysis_number += 1
        return 0
    else:
        print("\n⚠ Some analyses encountered issues. Please review the output above.")
        print(f"\nAnalysis #{analysis_number} completed with errors at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*80 + "\n")
        return 1


if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Flight Simulation Data Analysis Pipeline')
    parser.add_argument('--run-now', action='store_true', 
                        help='Bypass callback wait and run analysis immediately with available data')
    parser.add_argument('--run-number', type=str, default=None,
                        help=f'Run number for output directory naming (default: {RUN_NUMBER})')
    args = parser.parse_args()
    
    # Update RUN_NUMBER if provided
    if args.run_number is not None:
        RUN_NUMBER = args.run_number
        RUN_NUMBER_EXPLICIT = True
    
    # If --run-now is specified, run analysis immediately and exit
    if args.run_now:
        print("Running analysis immediately with available data (--run-now mode)")
        try:
            exit_code = run_flight_simulation_analysis()
        finally:
            # Ingescape is initialized at module load time, including in
            # --run-now mode. Stop it explicitly before Python tears down the
            # underlying ZeroMQ sockets.
            igs.stop()
        sys.exit(exit_code)

    if not Ingescape_Agent:
        sys.exit(run_flight_simulation_analysis())
    else:
        try:
            while not is_interrupted:
                time.sleep(0.1)
                # main loop
        except Exception as e:
            igs.error(f"Exception in main loop: {e}")
        finally:
            # Cleanup logging
            if log_file_handle:
                sys.stdout = sys.stdout.original_stream
                sys.stderr = sys.stderr.original_stream
                log_file_handle.close()
        igs.stop()
