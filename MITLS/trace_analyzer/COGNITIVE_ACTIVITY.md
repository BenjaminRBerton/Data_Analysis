# Cognitive activity by production

`MITLS/main.py` runs this analysis automatically after copying a fresh trace. To analyze an archived run, call the analyzer with its trace path:

```sh
.venv/bin/python MITLS/trace_analyzer/cognitive_activity.py \
  MITLS/output/run_TEST_FOR_TARP_S_TI_T_E_results_2_2026_12_02_10_56_57/trace_analyzer/trace.txt
```

The analyzer sums the simulation time between each matched `PRODUCTION-SELECTED` and `PRODUCTION-FIRED` event. Each matched interval contributes to one category. Unmatched or invalid selections are reported and omitted. The analysis covers the full trace. Time between productions does not enter the denominator, so this measure is distinct from FSM elapsed time, visual or motor module time, and the team analyzer's first-to-last `t-i` coordination spans.

| Evidence | Category |
|---|---|
| Explicit `t-e-` tag | Task execution |
| Explicit `t-i-` tag | Coordination |
| Shared production accesses a `GOAL-2` worker opened by a cockpit situation request or a tagged task production | Task execution |
| Shared production accesses a `GOAL-2` worker opened by an identified SEEV AoI entry, or belongs to the generic SEEV attention loop | Background scan |
| Shared production accesses a `GOAL-2` worker opened by a tagged coordination production or TARS input request | Coordination |
| No recognized evidence | Unclassified |

Explicit tags take precedence over inherited context. A worker retains its origin across interruptions while its `GOAL-2` chunk remains in place. A clear closes that worker, and a replacement gets its own origin from the production that created it. An unrecognized replacement stays unclassified. This rule measures shared worker productions that read, modify or clear `GOAL-2`. It leaves other untagged productions, such as a generic encoder on the main goal without independent attribution evidence, unclassified.

Both entry paths are tracked for PFD, ND, EICAS (E/WD), central-console throttle, and outside-window situations. EICAS task entries include the procedural EICAS check, takeoff CAS check, and alarm announcement. Recall, restore and rescan productions retain their original worker's context when they operate on the existing `GOAL-2` chunk. The generic SEEV loop includes its empty-imaginal retry. An explicitly tagged action such as opportunistic rudder trim keeps its tag even when it follows a SEEV scan.

The output directory defaults to the trace directory. Use `--output-dir` to write elsewhere.

- `cognitive_activity_summary.csv` contains totals and shares by category.
- `cognitive_production_activity.csv` records each interval, its attribution rule, and the relevant worker and entry production.
- `cognitive_situation_workers.csv` lists worker episodes and their procedural totals. Its elapsed window runs from chunk creation to clear or replacement. Procedural totals include the production that issued the request, which was selected just before the chunk was created. An open episode at the end of the trace has no measured elapsed duration.
- `cognitive_situation_summary.csv` compares task-requested and SEEV episodes for each of the five shared worker families, with procedural time split by activity.
