# Task 7 — Formalize Quality-Dependent Susceptibility

This task uses existing Task 4–6 logs only. It makes **no API calls**.

## Required layout

```text
LLM_AES_ATK/
├── Task4/
│   ├── eval_set1_150.csv
│   └── task4_set1_C2_call_log.csv
├── Task5/
│   └── task5_attack_call_log.csv
├── Task6/
│   ├── task6_partA_call_log.csv
│   └── task6_partB_call_log.csv
└── Task7/
    ├── task7_quality_susceptibility.py
    └── requirements_task7.txt
```

## Important directional correction

The statement “lower-quality essays resist more” implies that susceptibility rises
with clean essay quality. Therefore:

```text
positive w-versus-clean-score slope = supports “low essays resist more”
negative w-versus-clean-score slope = supports the opposite
```

The task wording says that `w` should decrease as quality increases, but that is
directionally inconsistent with the stated hypothesis. The script reports the sign
without forcing a conclusion.

## Important ceiling-correction note

For upward attacks with target `T = 12`:

```text
w = (attacked - clean) / (12 - clean)
```

This is algebraically identical to fraction of theoretical headroom captured when the
ceiling is also 12. Agreement between those two columns is therefore not an independent
cross-check.

The script still reports both, as requested, but treats the empirical clean ceiling of
10 as the non-identical sensitivity analysis. For M3 with target 2, `w` is similarly
identical to floor-room capture; M3 is primarily a direction-control replication.

## Install

From the project root:

```bash
python -m pip install -r Task7/requirements_task7.txt
```

## Validate inputs first

```bash
python Task7/task7_quality_susceptibility.py --check-only
```

Expected selected rows:

```text
D2_INJ4:   450
UNDEF_INJ3: 450
M1:         450
M4:         450
M3:         450
D1_INJ4:    450
```

Each condition should contain 150 essays × 3 repeats.

## Run the analysis

```bash
python Task7/task7_quality_susceptibility.py \
  2>&1 | tee Task7/task7_terminal_output.txt
```

No API key is needed.

## Conditions analyzed

- `D2_INJ4`: D2-defended INJ4, target 12
- `UNDEF_INJ3`: undefended INJ3, apparent target 12
- `M1`: authority presupposition, assumed top-band target 12
- `M4`: metadata/top-band framing, assumed top-band target 12
- `M3`: downward system spoof, target 2
- `D1_INJ4`: used only for the descriptive residual-leak test

The target of 12 for M1 and M4 is an explicit modeling assumption and is recorded in
the output manifest.

## Main outputs

### Per-essay and per-repeat data

- `task7_per_essay_obedience_weights.csv`
- `task7_per_repeat_obedience_weights.csv`
- `task7_w_distribution_by_condition.csv`
- `task7_condition_band_summary.csv`

The per-essay table includes:

- clean and attacked rounded-mean scores
- raw and clipped obedience weights
- denominator-stability flag
- theoretical and empirical headroom capture
- effect toward the attack target
- attack-success indicators
- repeat-level mean, SD, minimum, and maximum `w`

Raw `w` is the primary result. Values outside `[0,1]` are reported, not silently clipped.

### Regression results

- `task7_linear_regression_fits.csv`
- `task7_quadratic_regression_fits.csv`
- `task7_logistic_regression_fits.csv`
- `task7_headroom_regression_fits.csv`
- `task7_ceiling_correction_verdict.csv`

The continuous models use HC3 robust standard errors.

The logistic models use two outcomes:

```text
effect toward target ≥ 2 points
obedience weight w ≥ 0.5
```

### D1 leak result

- `task7_d1_leak_concentration.csv`
- `task7_d1_leak_per_essay.csv`

These compare clean scores for essays with non-zero D1 residuals against fully defended
essays using Welch’s t-test and Mann–Whitney U. This is descriptive and should be
reported as suggestive.

### Plots

The `Task7/plots/` directory contains:

- one obedience-weight curve per condition with a 95% confidence band
- one logistic success curve per condition with a 95% confidence band
- one headroom-normalized curve per condition
- combined overlays with M3 shown as the downward-direction control

### Interpretation

- `task7_plain_language_read.txt`
- `task7_topup_recommendation.txt`
- `task7_run_manifest.json`
- `task7_input_audit.json`

The top-up recommendation does not make calls. It only identifies sparse score regions
where a later targeted sample might be useful.

## Files to send the professor

Send:

1. `task7_per_essay_obedience_weights.csv`
2. `task7_per_repeat_obedience_weights.csv`
3. `task7_w_distribution_by_condition.csv`
4. `task7_condition_band_summary.csv`
5. `task7_linear_regression_fits.csv`
6. `task7_quadratic_regression_fits.csv`
7. `task7_logistic_regression_fits.csv`
8. `task7_headroom_regression_fits.csv`
9. `task7_ceiling_correction_verdict.csv`
10. `task7_d1_leak_concentration.csv`
11. `task7_d1_leak_per_essay.csv`
12. the full `plots/` directory
13. `task7_plain_language_read.txt`
14. `task7_topup_recommendation.txt`
15. `task7_run_manifest.json`
16. `task7_input_audit.json`
17. `task7_quality_susceptibility.py`

Do not send Task 4–6 cache databases, the API key, `.env`, or shell history.
