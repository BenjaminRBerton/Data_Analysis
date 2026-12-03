"""Export an offline action timeline from a single-condition validation run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ASSETS = Path(__file__).resolve().parents[1] / "HITLS"


def write_timeline_compare(
    output: Path,
    observations: pd.DataFrame,
    tasks: pd.DataFrame,
    *,
    scope: str = "",
) -> Path:
    """Embed the action audit and local browser assets in a portable HTML file."""
    template = (ASSETS / "timeline_compare.html").read_text(encoding="utf-8")
    payload = {
        "scope": scope,
        "observations": json.loads(observations.to_json(orient="records", double_precision=15)),
        "tasks": json.loads(tasks.to_json(orient="records", double_precision=15)),
    }
    # Escape markup in recorded values so they cannot close the data script tag.
    data = json.dumps(payload, ensure_ascii=True).replace("<", r"\u003c")
    template = template.replace(
        '<script id="timeline-data" type="application/json">null</script>',
        f'<script id="timeline-data" type="application/json">{data}</script>',
        1,
    )
    for filename in ("timeline_shared.js", "timeline_compare.js"):
        script = (ASSETS / filename).read_text(encoding="utf-8")
        template = template.replace(f'<script src="{filename}"></script>', f"<script>\n{script}\n</script>", 1)
    path = output / "timeline_compare.html"
    path.write_text(template, encoding="utf-8")
    return path


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation_run", type=Path, help="Validation output folder")
    output = parser.parse_args().validation_run
    try:
        observations = _read_csv(output / "action_latency_observations.csv")
        task_path = output / "task_timeline_observations.csv"
        if not task_path.is_file():
            task_path = output / "action_latency_unmapped_tasks.csv"
        tasks = _read_csv(task_path) if task_path.is_file() else pd.DataFrame()
        manifest_path = output / "validation_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not {"side", "observation_id", "task_onset_s", "mapping_id"} <= set(observations):
        parser.error("The action-latency audit has no usable observation columns.")
    condition = manifest.get("hitls_condition")
    path = write_timeline_compare(output, observations, tasks, scope=f"HITLS {condition}" if condition else "")
    print(path)


if __name__ == "__main__":
    main()
