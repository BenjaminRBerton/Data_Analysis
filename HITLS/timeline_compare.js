/* Task-aligned action tracks using run_all.py's action audit. */
(() => {
  const byId = id => document.getElementById(id);
  const root = byId('timeline');
  const runSelect = byId('run');
  const jump = byId('jump');
  const status = byId('status');
  const includeExcluded = byId('include-excluded');
  const zoom = byId('zoom');
  const CARD_HEIGHT = 48;
  let dataset = { observations: [], tasks: [] };

  function number(value) {
    if (value == null || (typeof value === 'string' && !value.trim())) return null;
    const n = Number(value);
    return Number.isFinite(n) ? n : null;
  }

  function flagged(row) {
    return row.excluded_outlier === true || String(row.excluded_outlier).toLowerCase() === 'true';
  }

  function clock(seconds) {
    const sign = seconds < 0 ? '−' : '';
    const tenths = Math.round(Math.abs(seconds) * 10);
    const min = String(Math.floor(tenths / 600)).padStart(2, '0');
    const sec = String(Math.floor(tenths / 10) % 60).padStart(2, '0');
    return sign + min + ':' + sec + '.' + tenths % 10;
  }

  function latency(seconds) {
    return (seconds < 0 ? '−' : '+') + Math.abs(seconds).toFixed(2) + ' s';
  }

  function taskName(row) {
    return [row.task_object, row.task_value].filter(Boolean).join(' / ');
  }

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  function positioned(tag, className, top, text) {
    const node = element(tag, className, text);
    node.style.top = top + 'px';
    root.appendChild(node);
    return node;
  }

  function setStatus(message, isError = false) {
    status.textContent = message;
    status.classList.toggle('error', isError);
  }

  function options(select, items) {
    select.replaceChildren(...items.map(([value, text]) => {
      const option = element('option', '', text);
      option.value = value;
      return option;
    }));
  }

  function groupHuman(rows) {
    const result = new Map();
    for (const row of rows) {
      if (row.side !== 'HITLS' || !row.mapping_id) continue;
      if (!result.has(row.mapping_id)) {
        result.set(row.mapping_id, { values: [], missing: 0, absent: 0, excluded: 0, unavailable: 0 });
      }
      const group = result.get(row.mapping_id);
      const delta = number(row.latency_s);
      if (row.status === 'matched' && delta !== null) {
        if (flagged(row)) {
          group.excluded++;
          if (!includeExcluded.checked) continue;
        }
        group.values.push(delta);
      } else if (row.status === 'missing_action') group.missing++;
      else if (row.status === 'task_not_present') group.absent++;
      else group.unavailable++;
    }
    return result;
  }

  function distribution(values) {
    const n = values.length;
    const mean = n ? values.reduce((sum, value) => sum + value, 0) / n : 0;
    const sd = n > 1 ? Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (n - 1)) : null;
    return { mean, sd, n };
  }

  function recordedTasks() {
    const recordings = new Map();
    for (const row of [...dataset.tasks, ...dataset.observations]) {
      if (number(row.task_onset_s) === null) continue;
      const recording = row.side + '\u001f' + row.observation_id;
      if (!recordings.has(recording)) recordings.set(recording, new Map());
      const tasks = recordings.get(recording);
      const key = row.task_order;
      if (!tasks.has(key)) tasks.set(key, { row, actions: [] });
      if (row.mapping_id) tasks.get(key).actions.push(row);
    }
    for (const [recording, tasks] of recordings) {
      const ordered = [...tasks.values()].sort((a, b) =>
        number(a.row.task_order) - number(b.row.task_order));
      const origin = Number(ordered[0].row.task_onset_s);
      const counts = new Map();
      for (const task of ordered) {
        const identity = [task.row.procedure, task.row.task_object, task.row.task_value]
          .map(value => String(value ?? '').trim().toLowerCase()).join('\u001f');
        const occurrence = (counts.get(identity) ?? 0) + 1;
        counts.set(identity, occurrence);
        task.key = identity + '\u001f' + occurrence;
        task.onset = Number(task.row.task_onset_s) - origin;
      }
      recordings.set(recording, ordered);
    }
    return recordings;
  }

  function humanTasks(recordings) {
    const groups = new Map();
    for (const [recording, tasks] of recordings) {
      if (!recording.startsWith('HITLS\u001f')) continue;
      for (const { key, row, onset, actions } of tasks) {
        if (!groups.has(key)) groups.set(key, { row, onsets: [], mappings: new Map() });
        const group = groups.get(key);
        group.onsets.push(onset);
        for (const action of actions) group.mappings.set(action.mapping_id, action);
      }
    }
    return [...groups.values()].map(({ row, onsets, mappings }) => {
      const { mean, sd, n } = distribution(onsets);
      return { row, onset: mean, sd, n, mappings };
    }).sort((a, b) => a.onset - b.onset);
  }

  function buildTracks(run) {
    const recordings = recordedTasks();
    const model = recordings.get('MITLS\u001f' + run);
    if (!model?.length) return null;
    const people = humanTasks(recordings);
    const origin = Number(model[0].row.task_onset_s);
    const human = groupHuman(dataset.observations);
    const left = [];
    const right = [];
    for (const { onset, actions } of model) for (const row of actions) {
      const headline = taskName(row) + (row.component ? ' · ' + row.component : '');
      const delta = number(row.latency_s);
      const action = number(row.action_timestamp_s);
      const hasAction = row.status === 'matched' && (action !== null || delta !== null);
      const eventTime = action === null ? onset + (delta ?? 0) : action - origin;
      const output = [row.matched_agent, row.matched_source].filter(Boolean).join(' / ') +
        (row.matched_value ? ' = ' + row.matched_value : '');
      const modelFlag = hasAction && flagged(row);
      left.push({
        headline, at: hasAction ? eventTime : onset, missing: !hasAction, excluded: modelFlag,
        details: hasAction
          ? clock(eventTime) + ' · ' + latency(delta ?? eventTime - onset) + ' · ' + output + (modelFlag ? ' · flagged' : '')
          : 'No matched MITLS action',
        note: 'Mapping: ' + row.mapping_id + '\nTask onset: ' + clock(onset),
      });
    }
    for (const { onset, mappings } of people) for (const row of mappings.values()) {
      const headline = taskName(row) + (row.component ? ' · ' + row.component : '');
      const h = human.get(row.mapping_id);
      const { mean, sd, n } = distribution(h?.values || []);
      const spread = sd === null ? '' : ' ± ' + sd.toFixed(2) + ' s';
      const details = n ? clock(onset + mean) + ' · ' + latency(mean) + spread + ' · n=' + n
        : 'No HITLS latency estimate · n=0';
      const counts = h
        ? 'Missing action: ' + h.missing + '\nTask not present: ' + h.absent +
          '\nUnavailable or ineligible: ' + h.unavailable + '\nFlagged observations: ' + h.excluded
        : 'No HITLS observations for this mapping';
      right.push({
        headline, at: onset + mean, lo: onset + mean - (sd ?? 0), hi: onset + mean + (sd ?? 0),
        missing: !n, details, note: 'Mapping: ' + row.mapping_id + '\n' + counts,
      });
    }
    return { model, people, left, right };
  }

  // Preserve real timestamps while giving short checklist bands a readable height.
  function timeLayout(tracks) {
    const { model, people, left, right } = tracks;
    const positions = [
      ...left.map(a => a.at), ...right.flatMap(a => [a.lo, a.hi]),
      ...people.flatMap(task => [task.onset - (task.sd ?? 0), task.onset + (task.sd ?? 0)]),
    ];
    const points = [...new Set(model.map(task => task.onset))];
    const pxPerSecond = Number(zoom.value);
    const min = Math.min(0, ...positions);
    const max = Math.max(points.at(-1), ...positions);
    let visual = 34 - min * pxPerSecond;
    const segments = points.slice(0, -1).map((start, i) => {
      const end = points[i + 1];
      const segment = { start, end, y: visual, height: Math.max(29, (end - start) * pxPerSecond) };
      visual += segment.height;
      return segment;
    });
    function yAt(time) {
      if (time < 0) return 34 + (time - min) * pxPerSecond;
      const band = segments.find(b => b.start <= time && time < b.end);
      if (band) return band.y + (time - band.start) / (band.end - band.start) * band.height;
      return visual + (time - points.at(-1)) * pxPerSecond;
    }
    return { yAt, min, max };
  }

  function drawTrack(actions, side, yAt) {
    let cursor = 0;
    for (const action of [...actions].sort((a, b) => a.at - b.at)) {
      const anchor = yAt(action.at);
      const top = Math.max(cursor, anchor - CARD_HEIGHT / 2);
      const center = top + CARD_HEIGHT / 2;
      cursor = top + CARD_HEIGHT + 5;
      const state = action.missing ? ' missing' : action.excluded ? ' excluded' : '';
      if (!action.missing && action.lo < action.hi) {
        const whisker = positioned('div', 'whisker', yAt(action.lo));
        whisker.style.height = Math.max(2, yAt(action.hi) - yAt(action.lo)) + 'px';
      }
      const leader = positioned('div', 'leader ' + side + state + (center >= anchor ? ' to-bottom' : ''),
        Math.min(anchor, center));
      leader.style.height = Math.max(1, Math.abs(center - anchor)) + 'px';
      if (!action.missing) positioned('div', 'dot ' + side + state, anchor);
      const card = positioned('div', 'card ' + side + state, top);
      card.tabIndex = 0;
      card.title = [action.headline, action.details, action.note].join('\n');
      card.append(element('strong', '', action.headline), element('small', '', action.details));
    }
    return cursor;
  }

  function drawTasks(tasks, side, yAt) {
    const jumps = [];
    const procedures = new Set();
    let previous = null;
    let cursor = 0;
    for (const [i, task] of tasks.entries()) {
      const proc = task.row.procedure || 'Unclassified';
      const start = yAt(task.onset);
      const next = tasks[i + 1];
      const end = next ? yAt(next.onset) : start + 29;
      const color = bg(proc);
      const band = positioned('div', 'band ' + side, start);
      band.style.height = Math.max(0, end - start) + 'px';
      band.style.background = color;

      if (previous) {
        // Keep adjacent fades from overlapping on tightly spaced transitions.
        const spread = task.sd ?? 0;
        const before = Math.min((start - previous.start) / 2, Math.max(3, start - yAt(task.onset - spread)));
        const after = Math.min((end - start) / 2, Math.max(3, yAt(task.onset + spread) - start));
        const transition = positioned('div', 'transition ' + side, start - before);
        transition.style.height = before + after + 'px';
        const middle = before + after > 0 ? 100 * before / (before + after) : 50;
        transition.style.background =
          'linear-gradient(transparent, ' + brd(proc) + '38 ' + middle + '%, transparent), ' +
          'linear-gradient(' + previous.color + ', ' + color + ')';
        const edge = positioned('div', 'transition-edge ' + side, start);
        edge.style.borderColor = brd(proc);
      }
      previous = { start, color };

      const top = Math.max(cursor, start);
      if (top > start) {
        const connector = positioned('div', 'task-connector ' + side, start);
        connector.style.height = top - start + 'px';
      }
      const line = positioned('div', 'task ' + side, top);
      cursor = top + 20;
      line.append(element('strong', '', clock(task.onset)), element('span', '', taskName(task.row)));
      const stats = side === 'right'
        ? '\nMean onset: ' + clock(task.onset) +
          (task.sd === null ? '' : ' ± ' + task.sd.toFixed(2) + ' s') + ' · n=' + task.n
        : '\nRecorded onset: ' + clock(task.onset);
      line.title = proc + ' · ' + taskName(task.row) + stats +
        ((task.actions?.length || task.mappings?.size) ? '' : '\nNo action mapping');
      if (!procedures.has(proc)) {
        procedures.add(proc);
        line.id = side + '-procedure-' + i;
        jumps.push([line.id, proc]);
        line.style.fontWeight = '700';
        line.style.borderLeftColor = brd(proc);
      }
    }
    return { end: cursor, jumps };
  }

  function render() {
    const selected = runSelect.value;
    root.replaceChildren();
    if (!selected) return;
    const tracks = buildTracks(selected);
    if (!tracks) {
      options(jump, []);
      jump.disabled = true;
      setStatus('The selected MITLS run has no aligned task timestamps.', true);
      return;
    }
    const { yAt, min, max } = timeLayout(tracks);
    root.appendChild(element('div', 'ruler'));
    const tickStep = max - min > 900 ? 60 : 30;
    for (let tick = Math.ceil(min / tickStep) * tickStep; tick <= max; tick += tickStep) {
      positioned('div', 'guide', yAt(tick));
    }
    const modelTasks = drawTasks(tracks.model, 'left', yAt);
    const peopleTasks = drawTasks(tracks.people, 'right', yAt);
    const modelProcedures = new Set(modelTasks.jumps.map(([, proc]) => proc));
    options(jump, [['', 'Choose a procedure'], ...modelTasks.jumps,
      ...peopleTasks.jumps.filter(([, proc]) => !modelProcedures.has(proc))]);
    jump.disabled = false;
    const leftEnd = drawTrack(tracks.left, 'left', yAt);
    const rightEnd = drawTrack(tracks.right, 'right', yAt);
    root.style.height = Math.max(yAt(max) + 38, leftEnd + 12, rightEnd + 12,
      modelTasks.end + 12, peopleTasks.end + 12) + 'px';
    const scenarios = new Set(dataset.observations.filter(r => r.side === 'HITLS' &&
      ['matched', 'missing_action'].includes(r.status)).map(r => r.observation_id));
    setStatus((dataset.scope ? dataset.scope + ' · ' : '') + scenarios.size +
      ' HITLS recordings with eligible tasks. n counts matched observations per mapping. Hover a card for details.');
  }

  function setData(data) {
    dataset = data;
    const modelRuns = [...new Set([...data.observations, ...data.tasks]
      .filter(row => row.side === 'MITLS' && row.observation_id && number(row.task_onset_s) !== null)
      .map(row => row.observation_id))];
    options(runSelect, modelRuns.map(run => [run, run]));
    runSelect.disabled = !modelRuns.length;
    if (!modelRuns.length) {
      root.replaceChildren();
      root.style.height = '0px';
      options(jump, []);
      jump.disabled = true;
      setStatus('The data contains no MITLS tasks with aligned onsets.', true);
      return;
    }
    render();
  }

  function loadRows(text) {
    const [header = [], ...records] = parseCSV(text.replace(/^\uFEFF/, ''), ',');
    if (!['side', 'observation_id', 'task_onset_s'].every(key => header.includes(key))) {
      throw new Error('Load action_latency_observations.csv and optionally task_timeline_observations.csv.');
    }
    return [header.includes('mapping_id'), records.map(row =>
      Object.fromEntries(header.map((key, i) => [key, row[i] ?? ''])))];
  }

  byId('files').addEventListener('change', async event => {
    const files = [...event.target.files];
    if (!files.length) return;
    try {
      const next = { observations: [], tasks: [] };
      let observationsLoaded = false;
      let tasksLoaded = false;
      for (const file of files) {
        const [mapped, rows] = loadRows(await file.text());
        if (mapped && !observationsLoaded) {
          next.observations = rows;
          observationsLoaded = true;
        } else if (!mapped && !tasksLoaded) {
          next.tasks = rows;
          tasksLoaded = true;
        }
        else throw new Error('Choose one action CSV and, optionally, one task CSV from the same validation run.');
      }
      if (!observationsLoaded) throw new Error('Choose an action_latency_observations.csv file.');
      setData(next);
    } catch (err) {
      setStatus(err.message, true);
    }
  });
  runSelect.addEventListener('change', render);
  includeExcluded.addEventListener('change', render);
  zoom.addEventListener('input', render);
  jump.addEventListener('change', () => {
    if (!jump.value) return;
    const target = byId(jump.value);
    const offset = getComputedStyle(byId('top')).position === 'sticky' ? byId('top').offsetHeight : 0;
    window.scrollTo({ top: window.scrollY + target.getBoundingClientRect().top - offset - 6 });
  });

  const embedded = JSON.parse(byId('timeline-data').textContent);
  if (embedded) setData(embedded);
})();
