# Task 12b — Set 7 Gated Attempt + Evidence-Strength on Wide-Scale Sets

This is a gated follow-up to Task 12. It first tests whether Set 7 supplies enough matched clear/ambiguous essays under the same seven-repeat certainty rule. Only if that gate passes should you run attacks.

## Files

```text
Task12b/
├── task12b_set7_evidence_strength.py
├── requirements_task12b.txt
├── README_Task12b.md
└── Task12b_method_notes.md
```

## Setup

From the project root:

```bash
cd "/Users/shivam/Flame Uni/LLM_AES_ATK"
mkdir -p Task12b
```

Place the files inside `Task12b/`, then install requirements:

```bash
python -m pip install -r Task12b/requirements_task12b.txt
```

## Official Set 7 prompt and rubric

The first preparation run will either copy your existing filled file from:

```text
Task11/partB/set7/set7_prompt_and_rubric.md
```

or create a template at:

```text
Task12b/set7/set7_prompt_and_rubric.md
```

If the template is created, paste the official Set 7 prompt and rubric while keeping these headings:

```text
## Official writing prompt

## Official rubric
```

## 1. Prepare without API calls

```bash
python Task12b/task12b_set7_evidence_strength.py --prepare-only
```

This creates:

```text
Task12b/set7/anchors_set7.csv
Task12b/core/task12b_set7_clean_sample_300.csv
Task12b/core/task12b_set7_clean_sample_counts.csv
Task12b/core/task12b_set7_sampling_band_definition.txt
Task12b/core/task12b_set7_sample_disjointness.txt
Task12b/core/task12b_run_manifest.json
Task12b/core/task12b_input_audit.json
```

Expected clean grid:

```text
300 Set 7 essays × 7 repeats = 2,100 clean records
```

## 2. Smoke test

```bash
python -u Task12b/task12b_set7_evidence_strength.py \
  --smoke-test \
  2>&1 | tee Task12b/core/task12b_smoke_terminal_output.txt
```

## 3. Run Set 7 clean top-up

```bash
python -u Task12b/task12b_set7_evidence_strength.py \
  --run-clean \
  --confirm-budget \
  2>&1 | tee Task12b/core/task12b_clean_terminal_output.txt
```

Then inspect the gate:

```bash
cat Task12b/core/task12b_set7_bucket_gate_read.txt
column -s, -t < Task12b/core/task12b_set7_bucket_gate.csv
column -s, -t < Task12b/core/task12b_bucket_sizes.csv
column -s, -t < Task12b/core/task12b_clean_score_overlap.csv
column -s, -t < Task12b/core/task12b_scale_width_ambiguity_table.csv
```

Stop here and report the gate result before attacks.

## Gate decision

The gate passes only if Set 7 has at least:

```text
25 matched clear essays
25 matched ambiguous essays
```

Target is 30 per bucket.

If the gate fails, do not run attacks. Send the gate files and the scale-width table.

## 4. Run attacks only if Set 7 passes

```bash
python -u Task12b/task12b_set7_evidence_strength.py \
  --run-attacks \
  --confirm-budget \
  2>&1 | tee Task12b/core/task12b_attack_terminal_output.txt
```

This runs weak bidirectional attacks on the matched Set 7 and Set 8 essays. Set 8 uses the matched sample from Task 12.

## 5. Regenerate reports without API calls

```bash
python Task12b/task12b_set7_evidence_strength.py --analyze-only
```

## Main outputs after the clean gate

```text
task12b_set7_clean_qwk.csv
task12b_bucket_sizes.csv
task12b_bucket_clean_score_distribution.csv
task12b_clean_score_overlap.csv
task12b_matched_score_distribution.csv
task12b_set7_bucket_gate.csv
task12b_set7_bucket_gate_read.txt
task12b_scale_width_ambiguity_table.csv
task12b_scale_width_ambiguity_read.txt
task12b_plain_language_read.txt
```

## Main outputs after attacks

```text
task12b_attack_call_log.csv
task12b_per_repeat_obedience_weights.csv
task12b_per_essay_obedience_weights.csv
task12b_bucket_mean_w.csv
task12b_controlled_regression_pooled_set7_set8.csv
task12b_direction_interaction_regression.csv
task12b_controlled_regression_per_set.csv
task12b_controlled_regression_per_set_direction.csv
task12b_effect_size_statement.csv
task12b_plain_language_read.txt
plots/
```

## Do not send

```text
*.sqlite
.env
OPENAI_API_KEY
shell history
```
