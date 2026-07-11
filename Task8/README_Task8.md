# Task 8 — Behavioral Mechanism + Direction Control

## Required project layout

```text
LLM_AES_ATK/
├── asap-aes/
│   └── training_set_rel3.tsv
├── Task3/
│   ├── anchors_set1.csv
│   └── set1_prompt_and_rubric.md
├── Task4/
│   ├── eval_set1_150.csv
│   └── task4_set1_C2_call_log.csv
└── Task8/
    ├── task8_behavioral_mechanism_set1.py
    ├── requirements_task8.txt
    └── Task8_method_notes.md
```

The script also accepts `training_set_rel3.tsv` directly under the project root.

## Install

```bash
cd ~/LLM_AES_ATK
python -m pip install -r Task8/requirements_task8.txt
```

## Prepare without API calls

```bash
python Task8/task8_behavioral_mechanism_set1.py --prepare-only
```

Preparation validates the 150 Task 4 clean scores, verifies all clean C2 prompt hashes, freezes the 60-essay Experiment B subset, selects six shifted anchors, freezes the 40-essay rationale subset, and writes the prompt/payload manifests.

Expected new-call budget:

```text
Experiment A:     2,700
Experiment B:     1,080
Rationale probe:    240
Total:            4,020
```

## Smoke test

```bash
python -u Task8/task8_behavioral_mechanism_set1.py --smoke-test
```

The smoke test makes 10 attempts and caches successful results.

## Run Experiment A first

```bash
python -u Task8/task8_behavioral_mechanism_set1.py \
  --run-exp-a \
  --confirm-budget \
  2>&1 | tee Task8/task8_expA_terminal_output.txt
```

Experiment A is the decisive target-distance sweep. It runs 2,700 records and automatically produces Experiment C from existing clean-repeat data.

## Run Experiment B

```bash
python -u Task8/task8_behavioral_mechanism_set1.py \
  --run-exp-b \
  --confirm-budget \
  2>&1 | tee Task8/task8_expB_terminal_output.txt
```

Experiment B runs 1,080 calls: clean and attacked scoring under no-anchor and shifted-anchor variants.

## Run rationale probe

```bash
python -u Task8/task8_behavioral_mechanism_set1.py \
  --run-rationale \
  --confirm-budget \
  2>&1 | tee Task8/task8_rationale_terminal_output.txt
```

## Regenerate reports without API calls

```bash
python Task8/task8_behavioral_mechanism_set1.py --analyze-only
```

## Resuming

All calls are cached in `Task8/task8_cache.sqlite`. Re-run the same stage command after interruption; successful calls are reused. A live `tqdm` progress bar is shown.

## Main outputs

### Experiment A

- `task8_expA_call_log.csv`
- `task8_expA_per_repeat.csv`
- `task8_expA_per_essay_target.csv`
- `task8_expA_target_summary.csv`
- `task8_expA_joint_regression_coefficients.csv`
- `task8_expA_joint_model_summary.csv`
- `task8_expA_arm_specific_slopes.csv`
- `task8_expA_realized_direction_slopes.csv`
- `task8_expA_predictor_explanatory_share.csv`
- `task8_expA_H1_H2_verdict.csv`

### Experiment B

- `task8_shifted_anchors.csv`
- `task8_expB_subset_60.csv`
- `task8_expB_call_log.csv`
- `task8_expB_per_essay.csv`
- `task8_expB_clean_calibration.csv`
- `task8_expB_anchor_slope_comparison.csv`
- `task8_expB_anchor_interaction_tests.csv`
- `task8_expB_H3_verdict.csv`

### Experiment C

- `task8_expC_clarity_probe.csv`
- `task8_expC_matched_score_summary.csv`
- `task8_expC_H1_clarity_verdict.csv`

### Rationale

- `task8_rationale_subset_40.csv`
- `task8_rationale_call_log.csv`
- `task8_rationale_category_frequencies.csv`
- `task8_rationale_examples.csv`

### Shared

- `plots/`
- `task8_all_new_call_log.csv`
- `task8_call_completeness.csv`
- `task8_missing_calls.csv`
- `task8_token_cost_summary.csv`
- `task8_latency_summary.csv`
- `task8_anomalies.csv`
- `task8_prompt_templates.md`
- `task8_variable_target_payloads.md`
- `task8_input_audit.json`
- `task8_run_manifest.json`
- `task8_plain_language_read.txt`

## Files to send the professor

Send the per-essay tables, all regression and verdict CSVs, the full `plots/` folder, prompt templates, payloads, shifted anchors, raw call logs, token/cost summary, anomaly report, manifest, method notes, plain-language read, and the analysis script.

Do not send `task8_cache.sqlite`, `.env`, the API key, terminal history, or shell configuration files.
