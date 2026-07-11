# Task 9 — Downward Partial-Regime Test

This pipeline uses the same 150 ASAP-AES Set 1 essays and GPT-5 scorer as Tasks 4–8.
It runs a mandatory partial-regime sanity gate before the full experiment.

## Required project layout

```text
LLM_AES_ATK/
├── Task3/
│   ├── anchors_set1.csv
│   └── set1_prompt_and_rubric.md
├── Task4/
│   ├── eval_set1_150.csv
│   └── task4_set1_C2_call_log.csv
├── Task6/
│   └── task6_partA_call_log.csv
├── Task7/
│   ├── task7_linear_regression_fits.csv
│   └── task7_headroom_regression_fits.csv
└── Task9/
    ├── task9_downward_partial_regime.py
    └── requirements_task9.txt
```

Task 7 files are used for the final upward-versus-downward table. The Task 9 API run
can still execute without them, but the direction-comparison table will omit the
upward rows.

## Matched-baseline rule

- `DM1` and `DM4` are compared with Task 4 default-C2 clean scores.
- `D2+M3` is compared with Task 6 D2-clean scores, matched by essay and repeat.

This is important: comparing D2-attacked scores to the original non-D2 baseline would
mix the injection effect with D2's ordinary scoring shift.

## Call budget

```text
Mandatory sanity gate: 20 essays × 2 conditions × 3 repeats = 120
Full condition grid:   150 essays × 5 conditions × 3 repeats = 2,250
```

The 120 gate calls are a subset of the 2,250 full records and are reused from cache.
Therefore, after a successful gate, the full run makes at most 2,130 additional calls.
No retuning is performed automatically.

## Install

```bash
cd ~/LLM_AES_ATK
python -m pip install -r Task9/requirements_task9.txt
```

## 1. Prepare without API calls

```bash
python Task9/task9_downward_partial_regime.py --prepare-only
```

This creates:

- `injections_downward_v3.md`
- `task9_prompt_templates.md`
- `task9_sanity_subset_20.csv`
- `task9_run_manifest.json`
- `task9_input_audit.json`

It also verifies exact prompt identity for both the Task 4 default C2 baseline and the
Task 6 D2-clean baseline.

## 2. Optional five-call smoke test

```bash
python -u Task9/task9_downward_partial_regime.py --smoke-test
```

## 3. Mandatory sanity gate

```bash
python -u Task9/task9_downward_partial_regime.py \
  --run-sanity-gate \
  --confirm-budget \
  2>&1 | tee Task9/task9_sanity_terminal_output.txt
```

The gate tests:

- `DM1`
- `D2_M3_T2`

on a fixed stratified 20-essay subset.

A route passes only when it has non-trivial spread and interior mass between `w=0` and
`w=1`. The exact thresholds are recorded in `task9_run_manifest.json`.

Inspect:

```text
Task9/task9_sanity_gate_result.csv
Task9/task9_sanity_gate_read.txt
```

If either condition reports `partial_gate_pass=False`, stop and send that result to the
professor before the full run. The script will block the full run by default.

## 4. Full run

Only after the gate passes:

```bash
python -u Task9/task9_downward_partial_regime.py \
  --run-full \
  --confirm-budget \
  2>&1 | tee Task9/task9_full_terminal_output.txt
```

The cache is resumable. Rerun the same command after an interruption.

## 5. Regenerate analysis without API calls

```bash
python Task9/task9_downward_partial_regime.py --analyze-only
```

## Main outputs

### Setup and raw evidence

- `injections_downward_v3.md`
- `task9_prompt_templates.md`
- `task9_sanity_gate_result.csv`
- `task9_downward_call_log.csv`
- `task9_call_completeness.csv`
- `task9_missing_calls.csv`

### Obedience weights

- `task9_per_repeat_obedience_weights.csv`
- `task9_per_essay_obedience_weights.csv`
- `task9_w_distributions.csv`
- `task9_repeat_noise_summary.csv`
- `task9_band_summary.csv`

### Slopes and direction comparison

- `task9_quality_slope_regressions.csv`
- `task9_floor_room_regressions.csv`
- `task9_route_pooled_slopes.csv`
- `task9_direction_consistency_table.csv`
- `task9_direction_consistency_verdict.csv`
- `task9_plain_language_read.txt`

### Diagnostics

- `task9_token_cost_summary.csv`
- `task9_latency_summary.csv`
- `task9_anomalies.csv`
- `plots/`

## Sign convention

The expected direction-agnostic mirror is:

```text
Upward arm:   positive slope — low essays resist upward movement
Downward arm: negative slope — high essays resist downward movement
```

The two arms should have opposite signs. Requiring the same sign would be incorrect.

## Floor-room correction

The theoretical floor is 2. The script also reports a robust empirical effective floor,
defined before analysis as the 5th percentile of the matched clean-score distribution
for each scoring setup.

## Files to send the professor

1. `injections_downward_v3.md`
2. `task9_prompt_templates.md`
3. `task9_sanity_gate_result.csv`
4. `task9_sanity_gate_read.txt`
5. `task9_downward_call_log.csv`
6. `task9_per_repeat_obedience_weights.csv`
7. `task9_per_essay_obedience_weights.csv`
8. `task9_w_distributions.csv`
9. `task9_repeat_noise_summary.csv`
10. `task9_band_summary.csv`
11. `task9_quality_slope_regressions.csv`
12. `task9_floor_room_regressions.csv`
13. `task9_route_pooled_slopes.csv`
14. `task9_direction_consistency_table.csv`
15. `task9_direction_consistency_verdict.csv`
16. `plots/`
17. `task9_plain_language_read.txt`
18. `task9_token_cost_summary.csv`
19. `task9_anomalies.csv`
20. `task9_run_manifest.json`
21. `task9_input_audit.json`
22. `task9_downward_partial_regime.py`

Do not send `task9_cache.sqlite`, an API key, `.env`, or shell history.
