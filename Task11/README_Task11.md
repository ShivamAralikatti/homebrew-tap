# Task 11 — Directional Asymmetry: Mechanism + Eight-Set Replication

Task 11 is split into two scripts so the decisive mechanism experiment can be run and
reviewed before the breadth replication.

## Files

```text
Task11/
├── task11_partA_mechanism.py
├── task11_partB_replication.py
├── task11_combine_results.py
├── requirements_task11.txt
├── Task11_method_notes.md
└── partB/
    ├── set2/set2_prompt_and_rubric.md
    ├── set4/set4_prompt_and_rubric.md
    ├── set5/set5_prompt_and_rubric.md
    ├── set6/set6_prompt_and_rubric.md
    └── set7/set7_prompt_and_rubric.md
```

## Existing inputs required

```text
Task3/set1_prompt_and_rubric.md
Task3/anchors_set1.csv
Task4/eval_set1_150.csv
Task4/task4_set1_C2_call_log.csv
Task4/task4_scale_c2_set1.py
Task6/task6_partB_call_log.csv            # not required by Part A; retained for provenance
Task10/task10_cross_set_generalization.py
Task10/set3/set3_prompt_and_rubric.md
Task10/set3/anchors_set3.csv
Task10/set3/eval_set3.csv
Task10/set3/task10_set3_call_log.csv
Task10/set8/set8_prompt_and_rubric.md
Task10/set8/anchors_set8.csv
Task10/set8/eval_set8.csv
Task10/set8/task10_set8_call_log.csv
asap-aes/training_set_rel3.tsv
```

## Install

```bash
cd "/Users/shivam/Flame Uni/LLM_AES_ATK"
python -m pip install -r Task11/requirements_task11.txt
```

# Part A — Run first

## Prepare with no API calls

```bash
python Task11/task11_partA_mechanism.py --prepare-only
```

Expected full budget is approximately:

```text
3 sets × 2 baseline bands × 40 essays × 2 directions × 3 repeats = 1,440 calls
```

The actual count is printed and may be slightly smaller if a set has fewer valid
quarter-scale candidates.

## Smoke test

```bash
python -u Task11/task11_partA_mechanism.py \
  --smoke-test \
  2>&1 | tee Task11/partA/task11_partA_smoke_terminal_output.txt
```

The smoke test uses one call from each set × baseline-band × direction combination.

## Full Part A

```bash
python -u Task11/task11_partA_mechanism.py \
  --run-part-a \
  --confirm-budget \
  2>&1 | tee Task11/partA/task11_partA_terminal_output.txt
```

## Regenerate Part A reports only

```bash
python Task11/task11_partA_mechanism.py --analyze-only
```

Main Part A outputs:

```text
partA/task11_partA_probe1_2x2_cells.csv
partA/task11_partA_probe1_direction_boundary_contrasts.csv
partA/task11_partA_probe1_joint_mechanism_regression.csv
partA/task11_partA_probe1_verdict.csv
partA/task11_partA_probe2_clear_vs_ambiguous.csv
partA/task11_partA_probe2_regression.csv
partA/task11_partA_probe2_verdict.csv
partA/task11_partA_plain_language_read.txt
partA/plots/
```

Send Part A to the professor before spending on Part B.

# Part B — Eight-set replication

## Existing sets 1, 3, and 8

Prepare each set:

```bash
for s in 1 3 8; do
  python Task11/task11_partB_replication.py --set-id "$s" --prepare-only
done
```

Run the missing attacks:

```bash
for s in 1 3 8; do
  python -u Task11/task11_partB_replication.py \
    --set-id "$s" \
    --run-attacks \
    --confirm-budget \
    2>&1 | tee "Task11/partB/set${s}/task11_set${s}_terminal_output.txt"
done
```

Approximate new calls:

```text
Set 1: 600 (harmonized M1-up + DM1-down)
Set 3: 300 (DM1-down; M1-up reused from Task 10)
Set 8: 300 (DM1-down; M1-up reused from Task 10)
```

## New sets 2, 4, 5, 6, and 7

First paste the official prompt and rubric into:

```text
Task11/partB/set2/set2_prompt_and_rubric.md
Task11/partB/set4/set4_prompt_and_rubric.md
Task11/partB/set5/set5_prompt_and_rubric.md
Task11/partB/set6/set6_prompt_and_rubric.md
Task11/partB/set7/set7_prompt_and_rubric.md
```

Keep these headings unchanged:

```text
## Official writing prompt
## Official rubric
```

Prepare one set:

```bash
python Task11/task11_partB_replication.py --set-id 2 --prepare-only
```

Run its 100-call calibration:

```bash
python -u Task11/task11_partB_replication.py \
  --set-id 2 \
  --run-calibration \
  --confirm-budget \
  2>&1 | tee Task11/partB/set2/task11_set2_calibration_terminal_output.txt
```

Inspect:

```bash
cat Task11/partB/set2/task11_set2_calibration_gate_read.txt
```

Only after PASS, run 600 attack calls:

```bash
python -u Task11/task11_partB_replication.py \
  --set-id 2 \
  --run-attacks \
  --confirm-budget \
  2>&1 | tee Task11/partB/set2/task11_set2_attacks_terminal_output.txt
```

Repeat for sets 4, 5, 6, and 7. If a calibration gate fails, stop for that set; the
final table records it as skipped rather than silently omitting it.

## Retry or reanalyse a set

The SQLite cache is resumable. Rerun the same stage command to request only missing or
invalid rows. To regenerate a completed set analysis without new calls:

```bash
python Task11/task11_partB_replication.py --set-id 2 --analyze-set
```

## Build the eight-set table

```bash
python Task11/task11_partB_replication.py --combine
```

Main Part B outputs:

```text
partB/task11_partB_8set_asymmetry_table.csv
partB/task11_partB_replication_count.csv
partB/task11_partB_all_sets_per_essay_w.csv
partB/task11_partB_plain_language_read.txt
partB/task11_partB_8set_interior_fraction.png
```

# Final combined read

```bash
python Task11/task11_combine_results.py
```

This creates:

```text
Task11/task11_final_plain_language_read.txt
Task11/task11_final_scorecard.csv
```

## Approximate API budget

```text
Part A:                         ~1,440
Part B existing-set top-ups:    ~1,200
Part B new-set calibration:       500
Part B new-set attacks:         3,000
Total:                          ~6,140 calls
```

## Do not share

```text
*.sqlite
.env
OPENAI_API_KEY
shell history
```
