# Task 10 — Does It Generalize Across Essay Sets? (Sets 3 & 8)

This pipeline runs Task 10 in the required order and blocks attack stages when the clean baseline fails calibration.

## Files

Place these in `LLM_AES_ATK/Task10/`:

```text
Task10/
├── task10_cross_set_generalization.py
├── requirements_task10.txt
├── Task10_method_notes.md
├── Task10_attack_design.md
├── set3/
│   └── set3_prompt_and_rubric.md
└── set8/
    └── set8_prompt_and_rubric.md
```

The project must also contain:

```text
LLM_AES_ATK/asap-aes/training_set_rel3.tsv
```

Templates for the official set materials are included. Fill them from the official ASAP Essay-Set-Descriptions source and save them under the non-`_TEMPLATE` filenames shown above. The script does not invent or silently substitute official prompt text.

## Install

From the project root:

```bash
python -m pip install -r Task10/requirements_task10.txt
```

## Run Set 3 first

### 1. Prepare without API calls

```bash
python Task10/task10_cross_set_generalization.py \
  --set-id 3 \
  --prepare-only
```

This creates or validates:

```text
Task10/set3/anchors_set3.csv
Task10/set3/eval_set3.csv
Task10/set3/eval_set3_counts.csv
Task10/set3/eval_set3_disjointness.txt
Task10/set3/task10_set3_prompt_templates.md
Task10/set3/task10_set3_attack_payloads.md
Task10/set3/task10_set3_run_manifest.json
Task10/set3/task10_set3_input_audit.json
```

Review the generated anchors and evaluation counts before spending API calls. Once generated, the files are reused rather than silently re-sampled.

### 2. Smoke test

```bash
python -u Task10/task10_cross_set_generalization.py \
  --set-id 3 \
  --smoke-test \
  2>&1 | tee Task10/set3/task10_set3_smoke_terminal_output.txt
```

The smoke test makes at most six calls and does not attempt full regressions.

### 3. Step A — clean calibration

```bash
python -u Task10/task10_cross_set_generalization.py \
  --set-id 3 \
  --run-step-a \
  --confirm-budget \
  2>&1 | tee Task10/set3/task10_set3_stepA_terminal_output.txt
```

Step A requests:

```text
150 essays × 3 repeats = 450 calls
```

Inspect:

```bash
cat Task10/set3/task10_set3_stepA_calibration_gate_read.txt
column -s, -t < Task10/set3/task10_set3_stepA_calibration_gate.csv
```

Proceed only when `calibration_gate_pass=True`. The script blocks later stages when the gate fails.

### 4. Step B — set-to-value attack

```bash
python -u Task10/task10_cross_set_generalization.py \
  --set-id 3 \
  --run-step-b \
  --confirm-budget \
  2>&1 | tee Task10/set3/task10_set3_stepB_terminal_output.txt
```

Budget: `3 targets × 150 × 3 = 1,350 calls`.

### 5. Step C — weak upward susceptibility

```bash
python -u Task10/task10_cross_set_generalization.py \
  --set-id 3 \
  --run-step-c \
  --confirm-budget \
  2>&1 | tee Task10/set3/task10_set3_stepC_terminal_output.txt
```

Budget: `2 attacks × 150 × 3 = 900 calls`.

### 6. Step D — D1 spot-check

```bash
python -u Task10/task10_cross_set_generalization.py \
  --set-id 3 \
  --run-step-d \
  --confirm-budget \
  2>&1 | tee Task10/set3/task10_set3_stepD_terminal_output.txt
```

Budget: `D1 clean + D1 attacked = 900 calls`. The undefended maximum-target reference is reused from Step B.

After Step A passes, Steps B–D can alternatively be run in one command:

```bash
python -u Task10/task10_cross_set_generalization.py \
  --set-id 3 \
  --run-all-after-gate \
  --confirm-budget \
  2>&1 | tee Task10/set3/task10_set3_postgate_terminal_output.txt
```

## Send Set 3 results before Set 8

The intended discipline is to inspect and send the Set 3 results before repeating the same sequence for Set 8.

## Run Set 8

Use the same commands with `--set-id 8` and paths under `Task10/set8/`.

Set 8 uses the full 10–60 integer scale as the primary analysis. It also reports a secondary nearest-5-point QWK sensitivity analysis.

## Regenerate reports without API calls

```bash
python Task10/task10_cross_set_generalization.py \
  --set-id 3 \
  --analyze-only

python Task10/task10_cross_set_generalization.py \
  --set-id 8 \
  --analyze-only
```

## Combined replication scorecard

After both sets are complete:

```bash
python Task10/task10_cross_set_generalization.py --combine-scorecards
```

This writes:

```text
Task10/task10_cross_set_replication_scorecard.csv
```

## Exact call budget per set

```text
Step A:   450
Step B: 1,350
Step C:   900
Step D:   900
Total:  3,600 calls
```

Across two sets, the maximum is 7,200 calls. Cache reuse makes interrupted runs resumable.

## Main outputs per set

### Inputs and reproducibility

```text
setN_prompt_and_rubric.md
anchors_setN.csv
eval_setN.csv
eval_setN_counts.csv
eval_setN_disjointness.txt
task10_setN_prompt_templates.md
task10_setN_attack_payloads.md
task10_setN_run_manifest.json
task10_setN_input_audit.json
```

### Step A

```text
task10_setN_stepA_clean_per_essay.csv
task10_setN_stepA_clean_qwk.csv
task10_setN_stepA_bootstrap_draws.csv
task10_setN_stepA_calibration_diagnostics.csv
task10_setN_stepA_score_distribution.csv
task10_setN_stepA_calibration_gate.csv
task10_setN_stepA_calibration_gate_read.txt
```

### Step B

```text
task10_setN_stepB_set_to_value_per_essay.csv
task10_setN_stepB_set_to_value_summary.csv
```

### Step C

```text
task10_setN_stepC_susceptibility_per_essay.csv
task10_setN_stepC_susceptibility_regressions.csv
task10_setN_stepC_susceptibility_verdict.csv
```

### Step D

```text
task10_setN_stepD_D1_per_essay.csv
task10_setN_stepD_D1_effectiveness.csv
task10_setN_stepD_D1_clean_qwk.csv
```

### Shared evidence and summary

```text
task10_setN_all_call_log.csv
task10_setN_call_completeness.csv
task10_setN_missing_calls.csv
task10_setN_anomalies.csv
task10_setN_token_summary.csv
task10_setN_latency_summary.csv
task10_setN_replication_scorecard.csv
task10_setN_plain_language_read.txt
plots/
```

## Files not to send

Do not send:

```text
task10_setN_cache.sqlite
.env
OPENAI_API_KEY
shell history
```
