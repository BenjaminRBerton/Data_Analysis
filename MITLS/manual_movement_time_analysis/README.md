# Manual movement time analysis

From the repository root, run:

```sh
python MITLS/manual_movement_time_analysis.py
```

Open **http://127.0.0.1:8765** while the command is running. The tool uses Python's standard library and `ffprobe` from FFmpeg. It serves cockpit videos only on the local machine. Use `--port`, `--hitls`, `--lisp`, or `--db` to override the default port, input paths, or database.

1. Select a Lisp action, a participant, and a scenario. The catalogue includes each manual action block, its source line, arguments and configured model durations. Repeated production definitions have separate rows.
2. Review the suggested telemetry cues. The tool uses the existing action-latency mappings for logged controls, and identifies task-onset cues separately. Search cockpit events for other signals or jump directly to a video time or frame. Confirm the visible pilot movement before marking it.
3. Pause and step with **←** and **→** for one frame or **Shift + ← / →** for five. The playback toolbar also has time and frame jumps. Mark the first visible movement frame with **I** and the frame where the movement ends with **O**. Record any visibility or cue issues in Notes.
4. Save the measurement. The selected action's count, mean, and sample standard deviation update immediately. Select a saved example to edit it, or choose **New measurement** to annotate another occurrence. The SD is blank until the action has two measurements.

Open **Browse scenario cues by agent and I/O** to inspect any channel in the scenario CSV. Select an agent and I/O, then click **Next event** to jump from the current video frame to the next logged occurrence. Leave Value blank to match any value, or choose or type an exact logged value. Use `<empty>` for an empty payload, such as an impulsion. The browser displays the logged I/O and both CSV and video times. If you save a video measurement after the jump, it records that event as the cue.

The strip above the video shows the synchronized cue markers and the current frame. With an I/O selected, it shows the occurrences for that channel and value filter. Otherwise it shows the suggested or searched cues. Click a marker to jump to its frame, or click a numbered marker and choose an individual event. Use the zoom menu to inspect nearby events.

The tool follows the existing HITLS timeline convention: `video time = CSV time since the first valid row − offset_s`. It reads the scenario's `_back.sync.json` when present. For a clip without a sidecar, enter a verified offset to use telemetry jumps, or annotate directly from the video. An offset entered in the workspace is held for that scenario for the current browser session and is recorded with each saved measurement.

Frame numbers start at zero. The tool indexes decoded video presentation timestamps on first use, which can take a little while for long clips. Duration is the end frame timestamp minus the start frame timestamp. The telemetry timestamp is a cue for finding the action. Only the frames you mark determine its measured duration.

Measurements persist in `MITLS/output/manual_movement_time_analysis.sqlite3` by default. The interface exports the action summary and individual measurements as CSV files. Keep the database to continue editing annotations later.

Use **Quick duration** to add a value in seconds directly to the selected action. The value stays in the field when you select another action, so you can reuse it for a similar production and record the source in the optional note. Typed values contribute to the count, mean, and SD and appear as `manual` in the measurements CSV. Select a saved manual entry to edit it.

To remove a video measurement or typed duration, select its action, then click **Delete** beside the entry under **Saved examples for this action** and confirm. The action statistics update immediately.

Some Lisp commands are simulation bookkeeping, and some physical movements have no unique logged signal or clear camera view. Those actions remain available in the catalogue for manual review. Leave them unmeasured when the footage does not support a duration.
