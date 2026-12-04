"use strict";

const $ = (id) => document.getElementById(id);
const video = $("video");
let catalog;
let actionId;
let scenario;
let frames = [];
let videoDuration = 0;
let cues = [];
let taskOnsets = [];
let anchor = null;
let editing = null;
let editingManual = null;
let generation = 0;
let cueRequest = 0;
let seekingFrame = null;
let saving = false;
const offsets = new Map();
let logChannels = null;
let logHit = null;
let logRequest = 0;
let findingLogEvent = false;
let timelineRequest = 0;
let timelineChannel = [];
let timelineLoading = false;
let timelineGroup = [];
let timelineBounds = [0, 0];

function status(message, error = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
}

async function get(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const error = new DOMParser().parseFromString(await response.text(), "text/html");
    throw new Error(error.querySelectorAll("p")[1]?.textContent || response.statusText);
  }
  return response.json();
}

function api(resource, args) {
  return `/api/${resource}?${new URLSearchParams(args)}`;
}

function option(label, value) {
  return new Option(label, value);
}

function actionTable() {
  const query = $("action-search").value.trim().toLowerCase();
  const visible = catalog.actions.filter((action) =>
    [action.label, ...action.productions, action.model_production, action.name, ...action.parameters]
      .join(" ").toLowerCase().includes(query));
  $("actions").replaceChildren(...visible.map((action) => {
    const row = document.createElement("tr");
    row.classList.toggle("selected", action.id === actionId);
    const button = document.createElement("button");
    button.className = "action-link";
    button.textContent = action.label;
    button.setAttribute("aria-pressed", String(action.id === actionId));
    button.addEventListener("click", () => selectAction(action.id));
    const command = document.createElement("span");
    command.className = "command";
    const source = action.lisp_status === "current" ? `L${action.line}` : "Earlier model";
    command.textContent = `${source} · ${[action.name, ...action.parameters.filter(Boolean)].join(" ")}`;
    button.append(command);
    row.insertCell().append(button);
    for (const x of [action.n, action.mean_s?.toFixed(3) ?? "—", action.sd_s?.toFixed(3) ?? "—"]) {
      row.insertCell().textContent = x;
    }
    return row;
  }));
}

function showAction() {
  const action = catalog.actions.find((item) => item.id === actionId);
  if (!action) return;
  $("selected-action").textContent = action.label;
  const durations = Object.entries(action.durations).map(([slot, value]) => `${slot} ${value ?? "—"}`);
  const goal = Object.values(action.goal).filter(Boolean);
  const current = action.lisp_status === "current";
  $("action-details").textContent = [
    current ? `Lisp line ${action.line} · ${action.model_production}` : "Earlier model production",
    [action.name, ...action.parameters.filter(Boolean)].join(" "),
    goal.join(" / "), current ? `Model durations (s) · ${durations.join(" · ")}` : "",
    action.productions.length > 1 ? action.productions.join(" / ") : "",
  ].filter(Boolean).join(" | ");
  actionTable();
  savedList();
}

function savedList() {
  const rows = catalog.measurements.filter((row) => row.action === actionId);
  $("saved").replaceChildren(...rows.map((row) => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    if (row.entry_type === "manual") {
      button.textContent = `Manual · ${row.duration_s.toFixed(3)} s${row.note ? ` · ${row.note}` : ""}`;
      button.addEventListener("click", () => openManualDuration(row));
    } else {
      button.textContent = `${row.scenario} · frames ${row.start_frame}–${row.end_frame} · ${row.duration_s.toFixed(3)} s`;
      button.addEventListener("click", () => openMeasurement(row));
    }
    button.title = row.source_action;
    item.append(button);
    if (!row.counted_in_summary) {
      const copy = document.createElement("span");
      copy.className = "hint";
      copy.textContent = " · Counterpart copy, omitted from statistics";
      item.append(copy);
    }
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "delete-measurement";
    remove.textContent = "Delete";
    remove.title = `Delete ${button.textContent}`;
    remove.disabled = saving;
    remove.addEventListener("click", () => deleteMeasurement(row, button.textContent));
    item.append(remove);
    return item;
  }));
  if (!rows.length) {
    const item = document.createElement("li");
    item.textContent = "No saved measurements.";
    $("saved").append(item);
  }
}

function scenarioOptions() {
  const items = catalog.scenarios.filter((item) => item.participant === $("participant").value);
  $("scenario").replaceChildren(...items.map((item) => option(
    `${item.name}${item.video ? "" : " · no cockpit video"}`, item.id)));
  const best = items.find((item) => item.video && item.csv && item.offset_s !== null)
    ?? items.find((item) => item.video) ?? items[0];
  if (best) $("scenario").value = best.id;
}

function syncField() {
  const offset = currentOffset();
  const source = offsets.has(scenario?.id) ? "Manual offset"
    : scenario?.offset_s != null ? "Saved timeline offset" : "Sync offset unavailable";
  const facts = [source];
  if (!scenario?.csv) facts.push("No matching Ingescape CSV");
  if (!scenario?.video) facts.push("No matching rear cockpit video");
  if (offset === null && scenario?.csv && scenario?.video) facts.push("enter an offset to use telemetry jumps");
  $("sync-status").textContent = facts.join(" · ");
  renderTimeline();
  updateButtons();
}

function currentOffset() {
  return $("offset").value === "" ? null : $("offset").valueAsNumber;
}

function clearMeasurement(clearAnchor = true) {
  editing = null;
  if (clearAnchor) anchor = null;
  for (const id of ["start", "end", "note"]) $(id).value = "";
  $("save").textContent = "Save measurement";
  updateDuration();
  status("");
}

function updateButtons() {
  const ready = frames.length > 0 && video.readyState >= 2;
  for (const id of ["previous-five", "previous", "next", "next-five",
    "mark-start", "mark-end", "go-frame", "go-time", "scrub"]) {
    $(id).disabled = !ready;
  }
  $("play").disabled = !ready;
  $("jump-cue").disabled = !ready || !cues.length || !Number.isFinite(currentOffset());
  $("log-next").disabled = !ready || !Number.isFinite(currentOffset()) || !$("log-io").value || findingLogEvent;
  $("save").disabled = !ready || saving || !validRange();
  $("manual-save").disabled = saving || !actionId;
  for (const button of $("saved").querySelectorAll(".delete-measurement")) button.disabled = saving;
}

function selectAction(id) {
  if (actionId === id) return;
  actionId = id;
  resetManualEdit();
  manualStatus("");
  $("saved-status").textContent = "";
  clearMeasurement();
  showAction();
  loadCues("", true);
}

async function loadCues(search = "", auto = false) {
  const request = ++cueRequest;
  const selection = generation;
  cues = [];
  taskOnsets = [];
  $("cue").replaceChildren();
  renderTimeline();
  if (!scenario?.csv || !actionId) {
    $("cue-status").textContent = "No telemetry for this selection. Use video time or frame to navigate.";
    updateButtons();
    return;
  }
  $("cue-status").textContent = "Reading Ingescape cues…";
  updateButtons();
  try {
    const result = await get(api("cues", { scenario: scenario.id, action: actionId, search }));
    if (request !== cueRequest || selection !== generation) return;
    cues = result.cues;
    taskOnsets = result.task_onsets;
    renderTimeline();
    $("cue").replaceChildren(...cues.map((cue, i) =>
      option(`${cue.time.toFixed(3)} s · ${cue.kind} · ${cue.label}${cue.context ? ` · ${cue.context}` : ""}`, i)));
    $("cue-status").textContent = cues.length
      ? `${cues.length}${cues.length < result.total ? ` of ${result.total}` : ""} cues. Use the video to confirm the pilot and movement.`
      : "No matching cue. Search cockpit events or locate the movement directly in the video.";
    if (auto && video.readyState >= 2) jumpCue(false);
  } catch (error) {
    if (request === cueRequest && selection === generation) $("cue-status").textContent = error.message;
  }
  updateButtons();
}

async function loadScenario(measurement = null) {
  const selection = ++generation;
  scenario = catalog.scenarios.find((item) => item.id === $("scenario").value);
  resetLogBrowser();
  video.pause();
  video.removeAttribute("src");
  video.load();
  frames = [];
  videoDuration = 0;
  seekingFrame = null;
  clearMeasurement();
  $("position").textContent = scenario?.video ? "Indexing video frames…" : "Video unavailable";
  $("scrub").max = 0;
  $("offset").value = offsets.has(scenario?.id) ? offsets.get(scenario.id) : scenario?.offset_s ?? "";
  syncField();
  const cueLoading = loadCues();
  if (!scenario?.video) return;
  try {
    video.src = api("video", { scenario: scenario.id });
    const result = await get(api("frames", { scenario: scenario.id }));
    if (selection !== generation) return;
    frames = result.frames;
    videoDuration = result.duration;
    $("scrub").max = frames.length - 1;
    if (video.readyState < 2) {
      await Promise.race([
        new Promise((resolve) => video.addEventListener("loadeddata", resolve, { once: true })),
        new Promise((_, reject) => setTimeout(() => reject(new Error("Video did not load. Check browser MP4 support.")), 15000)),
      ]);
    }
    if (selection !== generation) return;
    updatePosition();
    renderTimeline(true);
    if (measurement) {
      if (!catalog.measurements.some((row) =>
        row.entry_type === "video" && row.id === measurement.id)) return;
      editing = measurement.id;
      $("offset").value = measurement.offset_s ?? "";
      offsets.set(scenario.id, measurement.offset_s ?? "");
      $("start").value = measurement.start_frame;
      $("end").value = measurement.end_frame;
      $("note").value = measurement.note;
      $("save").textContent = "Update measurement";
      if (measurement.anchor_csv_s !== null) {
        anchor = { time: measurement.anchor_csv_s, label: measurement.anchor_label };
      }
      seek(measurement.start_frame);
      syncField();
      updateDuration();
    } else {
      await cueLoading;
      if (selection === generation && !editing) jumpCue(false);
    }
  } catch (error) {
    if (selection === generation) {
      $("position").textContent = "Video unavailable";
      status(error.message, true);
    }
  }
}

function openMeasurement(row) {
  const item = catalog.scenarios.find((s) => s.id === row.scenario);
  if (!item?.video) {
    status("The original cockpit video is unavailable.", true);
    return;
  }
  if (item.video_name !== row.video_name) {
    status("The cockpit video filename differs from the one used for this measurement.", true);
    return;
  }
  $("participant").value = item.participant;
  scenarioOptions();
  $("scenario").value = item.id;
  loadScenario(row);
}

function frameAt(time) {
  let left = 0;
  let right = frames.length;
  while (left < right) {
    const mid = (left + right) >>> 1;
    if (frames[mid] <= time + 0.0005) left = mid + 1;
    else right = mid;
  }
  return Math.max(0, left - 1);
}

function updatePosition() {
  if (!frames.length) return;
  const frame = seekingFrame ?? frameAt(video.currentTime);
  $("scrub").value = frame;
  $("jump-frame").placeholder = frame;
  $("jump-time").placeholder = frames[frame].toFixed(3);
  $("position").textContent = `Frame ${frame} / ${frames.length - 1} · ${frames[frame].toFixed(3)} s`;
  updateTimelinePlayhead(frame);
  updateButtons();
}

function seek(frame, preserveLogHit = false) {
  if (!frames.length || !Number.isInteger(frame)) return;
  if (!preserveLogHit) logHit = null;
  frame = Math.min(frames.length - 1, Math.max(0, frame));
  video.pause();
  const timestamp = frames[frame];
  const next = frames[frame + 1] ?? Math.min(videoDuration, timestamp + 0.02);
  const target = Math.max(0, (timestamp + next) / 2);
  seekingFrame = frame;
  video.currentTime = target;
  updatePosition();
  if (!video.seeking) seekingFrame = null;
}

function stepFrame(amount) {
  seek((seekingFrame ?? frameAt(video.currentTime)) + amount);
}

function resetLogBrowser() {
  logRequest++;
  logChannels = logHit = null;
  findingLogEvent = false;
  for (const id of ["log-agent", "log-io", "log-values"]) $(id).replaceChildren();
  for (const id of ["log-agent", "log-io", "log-value"]) $(id).disabled = true;
  $("log-value").value = "";
  timelineRequest++;
  timelineChannel = [];
  timelineLoading = false;
  $("log-browser-status").textContent = "";
  if ($("log-browser").open) loadLogChannels();
}

async function loadLogChannels() {
  if (logChannels) return;
  const message = $("log-browser-status");
  if (!scenario?.csv) {
    message.textContent = "This scenario has no matching Ingescape CSV.";
    return;
  }
  const request = ++logRequest;
  message.textContent = "Reading scenario agents and I/O…";
  try {
    const channels = await get(api("log-channels", { scenario: scenario.id }));
    if (request !== logRequest) return;
    logChannels = channels;
    $("log-agent").replaceChildren(option("Choose an agent", ""),
      ...Object.keys(channels).map((agent) => option(agent, agent)));
    $("log-agent").disabled = false;
    message.textContent = "Choose an agent and I/O to browse logged events.";
  } catch (error) {
    if (request === logRequest) message.textContent = error.message;
  }
}

function selectLogAgent() {
  const sources = logChannels?.[$("log-agent").value] ?? [];
  $("log-io").replaceChildren(option("Choose an I/O", ""),
    ...sources.map((source) => option(source, source)));
  $("log-io").disabled = !sources.length;
  loadLogValues();
}

async function loadLogValues() {
  const request = ++logRequest;
  const source = $("log-io").value;
  logHit = null;
  findingLogEvent = Boolean(source);
  $("log-value").value = "";
  $("log-value").disabled = !source;
  $("log-values").replaceChildren();
  loadTimelineChannel();
  updateButtons();
  const message = $("log-browser-status");
  message.textContent = source ? "Reading logged values…" : "Choose an agent and I/O to browse logged events.";
  if (!source) return;
  try {
    const result = await get(api("log-values", {
      scenario: scenario.id, agent: $("log-agent").value, source,
    }));
    if (request !== logRequest) return;
    $("log-values").replaceChildren(...result.values.map((value) =>
      option(value || "Empty value", value || "<empty>")));
    message.textContent = result.total > result.values.length
      ? "Showing the first 200 distinct values. You can type any exact logged value or leave it blank."
      : "Leave Value blank to jump to events with any value. Use <empty> to match empty values.";
  } catch (error) {
    if (request === logRequest) message.textContent = error.message;
  } finally {
    if (request === logRequest) {
      findingLogEvent = false;
      updateButtons();
    }
  }
}

async function nextLogEvent() {
  if ($("log-next").disabled) return;
  const request = ++logRequest;
  video.pause();
  const offset = currentOffset();
  const currentFrame = seekingFrame ?? frameAt(video.currentTime);
  const value = $("log-value").value;
  const args = {
    scenario: scenario.id, agent: $("log-agent").value, source: $("log-io").value,
    start: frames[currentFrame] + offset - 0.000001, end: Math.min(videoDuration, video.duration) + offset,
  };
  if (!Number.isFinite(args.end)) return;
  if (value !== "") args.value = value === "<empty>" ? "" : value;
  if (logHit?.frame === currentFrame) args.after_index = logHit.index;
  findingLogEvent = true;
  updateButtons();
  const message = $("log-browser-status");
  message.textContent = "Finding the next event…";
  try {
    const { cue } = await get(api("log-next", args));
    if (request !== logRequest) return;
    if (value !== $("log-value").value || offset !== currentOffset() ||
        currentFrame !== (seekingFrame ?? frameAt(video.currentTime))) {
      message.textContent = "Search position or filter changed. Click Next event to search again.";
      return;
    }
    if (!cue) {
      message.textContent = "No matching event ahead in this video.";
      return;
    }
    const seconds = cue.time - offset;
    const frame = frameAt(seconds);
    logHit = { frame, index: cue.index };
    anchor = cue;
    seek(frame, true);
    message.textContent = `${cue.label} · CSV ${cue.time.toFixed(3)} s · video ${seconds.toFixed(3)} s`;
  } catch (error) {
    if (request === logRequest) message.textContent = error.message;
  } finally {
    if (request === logRequest) {
      findingLogEvent = false;
      updateButtons();
    }
  }
}

function jumpCue(explicit = true) {
  const offset = currentOffset();
  if (!Number.isFinite(offset) || !frames.length) return;
  const index = explicit ? $("cue").selectedIndex : cues.findIndex((cue) => cueInVideo(cue, offset));
  const cue = cues[index];
  if (!cue) return;
  // timeline.html uses CSV elapsed = video elapsed + offset.
  if (!cueInVideo(cue, offset)) {
    if (explicit) status("This cue falls outside the video. Check the sync offset or select another cue.", true);
    return;
  }
  $("cue").selectedIndex = index;
  jumpTimelineCue(cue);
  if (explicit) status(`Cue at ${(cue.time - offset).toFixed(3)} s in the video. Mark both movement endpoints to save.`);
}

function cueInVideo(cue, offset) {
  const time = cue.time - offset;
  return time >= frames[0] && time < videoDuration;
}

async function loadTimelineChannel() {
  const request = ++timelineRequest;
  const source = $("log-io").value;
  timelineChannel = [];
  timelineLoading = Boolean(source);
  renderTimeline();
  if (!source) return;
  const agent = $("log-agent").value;
  const value = $("log-value").value;
  const args = { scenario: scenario.id, agent, source };
  if (value !== "") args.value = value === "<empty>" ? "" : value;
  try {
    const { events } = await get(api("log-events", args));
    if (request !== timelineRequest) return;
    timelineChannel = events.map(([time, index, value]) => ({
      time, index, label: `${agent} / ${source} = ${value || "(empty value)"}`,
      short: `I/O: ${source} = ${value || "∅"}`,
    }));
  } catch (error) {
    if (request === timelineRequest) $("log-browser-status").textContent = error.message;
  } finally {
    if (request === timelineRequest) {
      timelineLoading = false;
      renderTimeline();
    }
  }
}

function shortCue(cue) {
  if (cue.short) return cue.short;
  if (cue.kind !== "task onset" && cue.label.includes(" / ")) {
    return `I/O: ${cue.label.slice(cue.label.indexOf(" / ") + 3)}`;
  }
  return cue.label;
}

function jumpTimelineCue(cue) {
  const offset = currentOffset();
  if (!frames.length || !Number.isFinite(offset)) return;
  const time = cue.time - offset;
  if (!cueInVideo(cue, offset)) return;
  const frame = frameAt(time);
  anchor = cue;
  logHit = cue.index == null ? null : { frame, index: cue.index };
  const selectedIndex = cues.indexOf(cue);
  if (selectedIndex >= 0) $("cue").selectedIndex = selectedIndex;
  seek(frame, true);
  $("timeline-caption").textContent = `${shortCue(cue)} · ${time.toFixed(3)} s`;
}

function showTimelineGroup(group) {
  timelineGroup = group;
  const offset = currentOffset();
  $("timeline-group").replaceChildren(option("Choose an event", ""), ...group.map((cue, index) =>
    option(`${(cue.time - offset).toFixed(3)} s · frame ${frameAt(cue.time - offset)} · ${cue.label}`, index)));
  $("timeline-group-label").hidden = false;
  $("timeline-group").focus();
}

function renderTimeline(recenter = false) {
  const track = $("cue-track");
  const markers = $("cue-markers");
  const onsetMarkers = $("task-onset-markers");
  markers.replaceChildren();
  onsetMarkers.replaceChildren();
  $("timeline-group-label").hidden = true;
  timelineGroup = [];
  const offset = currentOffset();
  const channel = $("log-io").value;
  const caption = $("timeline-caption");
  if (!frames.length || !Number.isFinite(videoDuration) || videoDuration <= 0) {
    $("frame-playhead").hidden = true;
    $("timeline-start").textContent = $("timeline-end").textContent = $("timeline-frame").textContent = "";
    timelineBounds = [0, 0];
    caption.textContent = "Ingescape cues";
    return;
  }

  const frame = seekingFrame ?? frameAt(video.currentTime);
  const current = Math.max(0, Math.min(videoDuration, frames[frame]));
  const span = Number($("timeline-scale").value) * 2;
  if (!span || span >= videoDuration) {
    timelineBounds = [0, videoDuration];
  } else if (recenter || Math.abs(timelineBounds[1] - timelineBounds[0] - span) > 0.000001
             || current < timelineBounds[0] || current > timelineBounds[1]) {
    const start = Math.max(0, Math.min(videoDuration - span, current - span / 2));
    timelineBounds = [start, start + span];
  }
  const [start, end] = timelineBounds;
  $("timeline-start").textContent = `${start.toFixed(1)} s`;
  $("timeline-end").textContent = `${end.toFixed(1)} s`;
  updateTimelinePlayhead(frame);

  if (!Number.isFinite(offset)) {
    caption.textContent = "Enter a sync offset to place Ingescape cues.";
    return;
  }
  const withinTimeline = (cue) => cueInVideo(cue, offset)
    && cue.time - offset >= start && cue.time - offset <= end;
  for (const onset of taskOnsets.filter(withinTimeline)) {
    const tick = document.createElement("button");
    tick.type = "button";
    tick.className = "task-onset-marker";
    tick.style.left = `${100 * (onset.time - offset - start) / (end - start)}%`;
    tick.title = `Task onset · ${onset.label} · video ${(onset.time - offset).toFixed(3)} s`;
    tick.setAttribute("aria-label", tick.title);
    tick.addEventListener("click", () => jumpTimelineCue(onset));
    onsetMarkers.append(tick);
  }
  const visible = (channel ? timelineChannel : cues)
    .filter((cue) => cue.kind !== "task onset" && withinTimeline(cue))
    .sort((a, b) => a.time - b.time);
  caption.textContent = channel && timelineLoading
    ? `Loading ${channel} cues…` : `${channel || "Ingescape cues"} · ${visible.length} in view`;
  const width = track.clientWidth;
  if (!width) return;
  const clusters = [];
  for (const cue of visible) {
    const x = (cue.time - offset - start) / (end - start) * width;
    const last = clusters.at(-1);
    if (last && x - last.x < 22) last.cues.push(cue);
    else clusters.push({ x, cues: [cue] });
  }
  for (const [i, cluster] of clusters.entries()) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "cue-marker";
    button.style.left = `${100 * cluster.x / width}%`;
    const first = cluster.cues[0];
    if (cluster.cues.length > 1) {
      const count = cluster.cues.length;
      button.classList.add("is-group");
      button.textContent = count > 99 ? "99+" : count;
      button.title = `${count} events · ${shortCue(first)}`;
      button.addEventListener("click", () => showTimelineGroup(cluster.cues));
    } else {
      const label = document.createElement("span");
      label.textContent = shortCue(first);
      const space = Math.min(cluster.x, width - cluster.x,
        (cluster.x - (clusters[i - 1]?.x ?? -width)) / 2,
        ((clusters[i + 1]?.x ?? width * 2) - cluster.x) / 2);
      label.style.maxWidth = `${Math.max(0, 2 * space - 4)}px`;
      button.append(label);
      button.title = `${first.label} · video ${(first.time - offset).toFixed(3)} s`;
      button.addEventListener("click", () => jumpTimelineCue(first));
    }
    button.setAttribute("aria-label", button.title);
    markers.append(button);
  }
}

function updateTimelinePlayhead(frame) {
  const time = Math.max(0, Math.min(videoDuration, frames[frame]));
  const [start, end] = timelineBounds;
  if (end <= start) return;
  if (time < start || time > end) {
    renderTimeline(true);
    return;
  }
  $("frame-playhead").hidden = false;
  $("frame-playhead").style.left = `${100 * (time - start) / (end - start)}%`;
  $("timeline-frame").textContent = `Frame ${frame} · ${frames[frame].toFixed(3)} s`;
}

function validRange() {
  const start = $("start").valueAsNumber;
  const end = $("end").valueAsNumber;
  return Number.isInteger(start) && Number.isInteger(end) && 0 <= start && start < end && end < frames.length;
}

function updateDuration() {
  const seconds = validRange() ? frames[$("end").valueAsNumber] - frames[$("start").valueAsNumber] : null;
  $("duration").textContent = seconds === null ? "" : `${seconds.toFixed(3)} s`;
  updateButtons();
}

function mark(id) {
  if (!frames.length) return;
  if (video.seeking) {
    status("Wait for the selected frame to display.", true);
    return;
  }
  video.pause();
  $(id).value = frameAt(video.currentTime);
  updateDuration();
}

async function save() {
  if (!validRange() || saving) return;
  const selectedAction = actionId;
  const selectedScenario = scenario.id;
  const data = {
    id: editing, action: actionId, scenario: scenario.id,
    start_frame: $("start").valueAsNumber, end_frame: $("end").valueAsNumber,
    anchor_csv_s: anchor?.time ?? null, anchor_label: anchor?.label ?? "",
    offset_s: currentOffset(), note: $("note").value,
  };
  saving = true;
  updateButtons();
  try {
    const result = await get("/api/measurements", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
    });
    if (selectedAction === actionId && selectedScenario === scenario?.id) {
      editing = result.id;
      $("save").textContent = "Update measurement";
      status("Measurement saved.");
    }
    catalog = await get("/api/catalog");
    showAction();
  } catch (error) {
    status(error.message, true);
  } finally {
    saving = false;
    updateButtons();
  }
}

function manualStatus(message, error = false) {
  $("manual-status").textContent = message;
  $("manual-status").classList.toggle("error", error);
}

function resetManualEdit() {
  editingManual = null;
  $("manual-save").textContent = "Add duration";
  $("manual-new").hidden = true;
}

function openManualDuration(row) {
  editingManual = row.id;
  $("manual-seconds").value = row.duration_s;
  $("manual-note").value = row.note;
  $("manual-save").textContent = "Update duration";
  $("manual-new").hidden = false;
  manualStatus("");
  $("manual-seconds").focus();
}

async function saveManualDuration(event) {
  event.preventDefault();
  if (!actionId || saving) return;
  const duration = $("manual-seconds").valueAsNumber;
  if (!Number.isFinite(duration) || duration < 0) return;
  const action = actionId;
  const updating = editingManual !== null;
  const data = {
    entry_type: "manual", action, id: editingManual,
    duration_s: duration, note: $("manual-note").value,
  };
  saving = true;
  updateButtons();
  try {
    await get("/api/measurements", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
    });
    catalog = await get("/api/catalog");
    showAction();
    if (action === actionId) {
      if (!updating) $("manual-seconds").select();
      manualStatus(updating ? "Duration updated." : "Duration added.");
    }
  } catch (error) {
    manualStatus(error.message, true);
  } finally {
    saving = false;
    updateButtons();
  }
}

async function deleteMeasurement(row, label) {
  if (saving || !window.confirm(`Delete this saved measurement?\n\n${label}\n\nThis cannot be undone.`)) return;
  saving = true;
  updateButtons();
  const feedback = $("saved-status");
  feedback.textContent = "";
  try {
    const { id, action, entry_type } = row;
    await get("/api/measurements/delete", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id, action, entry_type }),
    });
    if (actionId === action) {
      if (entry_type === "manual" && editingManual === id) {
        resetManualEdit();
        manualStatus("");
      }
      if (entry_type === "video" && editing === id && scenario?.id === row.scenario) clearMeasurement();
    }
    catalog = await get("/api/catalog");
    showAction();
    feedback.textContent = "Measurement deleted.";
  } catch (error) {
    feedback.textContent = error.message;
  } finally {
    saving = false;
    updateButtons();
  }
}

$("action-search").addEventListener("input", actionTable);
$("participant").addEventListener("change", () => { scenarioOptions(); loadScenario(); });
$("scenario").addEventListener("change", () => loadScenario());
$("offset").addEventListener("change", () => {
  logHit = null;
  if (scenario) offsets.set(scenario.id, currentOffset() ?? "");
  syncField();
  if (!editing && !anchor && !$("start").value && !$("end").value) jumpCue(false);
});
$("jump-cue").addEventListener("click", () => jumpCue());
$("suggested").addEventListener("click", () => loadCues());
$("log-browser").addEventListener("toggle", () => {
  if ($("log-browser").open) loadLogChannels();
});
$("log-agent").addEventListener("change", selectLogAgent);
$("log-io").addEventListener("change", loadLogValues);
$("log-value").addEventListener("input", () => { logHit = null; });
$("log-value").addEventListener("change", loadTimelineChannel);
$("log-next").addEventListener("click", nextLogEvent);
$("timeline-scale").addEventListener("change", () => renderTimeline(true));
$("timeline-group").addEventListener("change", () => {
  const selected = $("timeline-group").value;
  if (selected !== "") jumpTimelineCue(timelineGroup[Number(selected)]);
});
$("cue-track").addEventListener("click", (event) => {
  if (!frames.length || event.target.closest("button")) return;
  const rect = $("cue-track").getBoundingClientRect();
  const [start, end] = timelineBounds;
  seek(frameAt(start + (end - start) * (event.clientX - rect.left) / rect.width));
});
new ResizeObserver(() => renderTimeline()).observe($("cue-track"));
$("log-search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  loadCues($("log-search").value.trim());
});
$("play").addEventListener("click", () => {
  if (video.paused) video.play().catch((error) => status(error.message, true));
  else video.pause();
});
$("mute").addEventListener("click", () => {
  if (video.volume === 0) video.volume = 1;
  else video.muted = !video.muted;
});
$("volume").addEventListener("input", () => {
  video.volume = $("volume").valueAsNumber;
  video.muted = false;
});
video.addEventListener("volumechange", () => {
  const silent = video.muted || video.volume === 0;
  $("mute").textContent = silent ? "Unmute" : "Mute";
  $("volume").value = video.muted ? 0 : video.volume;
});
video.addEventListener("play", () => { $("play").textContent = "Pause"; });
video.addEventListener("pause", () => { $("play").textContent = "Play"; });
video.addEventListener("timeupdate", updatePosition);
video.addEventListener("seeked", () => { seekingFrame = null; updatePosition(); });
for (const [id, amount] of [["previous-five", -5], ["previous", -1], ["next", 1], ["next-five", 5]]) {
  $(id).addEventListener("click", () => stepFrame(amount));
}
$("scrub").addEventListener("input", () => seek($("scrub").valueAsNumber));
$("frame-form").addEventListener("submit", (event) => {
  event.preventDefault();
  seek($("jump-frame").valueAsNumber);
});
$("jump-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const time = $("jump-time").valueAsNumber;
  if (Number.isFinite(time)) seek(frameAt(time));
});
$("mark-start").addEventListener("click", () => mark("start"));
$("mark-end").addEventListener("click", () => mark("end"));
$("start").addEventListener("input", updateDuration);
$("end").addEventListener("input", updateDuration);
$("save").addEventListener("click", save);
$("new").addEventListener("click", () => clearMeasurement(false));
$("manual-form").addEventListener("submit", saveManualDuration);
$("manual-new").addEventListener("click", () => {
  resetManualEdit();
  manualStatus("");
  $("manual-seconds").focus();
});
document.addEventListener("keydown", (event) => {
  if (event.target.closest("input, select, textarea, button") || !frames.length || event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    stepFrame((event.key === "ArrowLeft" ? -1 : 1) * (event.shiftKey ? 5 : 1));
  } else if (event.key.toLowerCase() === "i") mark("start");
  else if (event.key.toLowerCase() === "o") mark("end");
});

async function init() {
  catalog = await get("/api/catalog");
  const participants = [...new Set(catalog.scenarios.map((item) => item.participant))];
  $("coverage").textContent = `${catalog.actions.length} movement rows`;
  $("participant").replaceChildren(...participants.map((pid) => option(pid, pid)));
  const first = catalog.scenarios.find((item) => item.csv && item.video && item.offset_s !== null)
    ?? catalog.scenarios.find((item) => item.video);
  if (first) $("participant").value = first.participant;
  scenarioOptions();
  actionId = catalog.actions[0]?.id;
  showAction();
  await loadScenario();
}

init().catch((error) => status(error.message, true));
