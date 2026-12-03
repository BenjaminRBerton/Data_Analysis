// Shared procedure colors and CSV/time helpers for the HITLS timelines.
const PROC_BG = {
  'IDLE': '#eef0f4', 'CREW BRIEFING': '#e8f5ee', 'BEFORE TAKEOFF': '#e8f0fa',
  'LINE-UP AND HOLD': '#fdf6e3', 'TAKEOFF': '#fff0f0',
  'ENG FAILURE DURING TAKEOFF': '#fff4e8', 'ENGINE FIRE': '#ffe8e8',
  'DECLARE PANPAN': '#f3e8ff', 'AFTER TAKEOFF': '#e8f8f5',
  'ENGINE FAILURE/PRECAUTIONARY SHUTDOWN': '#fdeaea',
};

const PROC_BORDER = {
  'IDLE': '#b0b8c8', 'CREW BRIEFING': '#2e7d52', 'BEFORE TAKEOFF': '#1e5a9e',
  'LINE-UP AND HOLD': '#a07820', 'TAKEOFF': '#c03030',
  'ENG FAILURE DURING TAKEOFF': '#c06020', 'ENGINE FIRE': '#c01818',
  'DECLARE PANPAN': '#7030a0', 'AFTER TAKEOFF': '#207080',
  'ENGINE FAILURE/PRECAUTIONARY SHUTDOWN': '#a03030',
};

function bg(p)  { return PROC_BG[p]     || '#f0f2f5'; }
function brd(p) { return PROC_BORDER[p] || '#9aa0ae'; }

function parseCSV(text, delim = ';') {
  const rows = [];
  let row = [], field = '', inQ = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQ) {
      if (ch === '"') {
        if (text[i + 1] === '"') { field += '"'; i++; }
        else inQ = false;
      } else {
        field += ch;
      }
    } else {
      if      (ch === '"')  { inQ = true; }
      else if (ch === delim){ row.push(field); field = ''; }
      else if (ch === '\n') {
        row.push(field); field = '';
        if (row.some(c => c !== '')) rows.push(row);
        row = [];
      } else if (ch !== '\r') { field += ch; }
    }
  }
  if (row.length || field !== '') {
    row.push(field);
    if (row.some(c => c !== '')) rows.push(row);
  }
  return rows;
}
