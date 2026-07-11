# Task 3 prompt templates actually used

Generated: 2026-06-17T11:09:43.185573+00:00

## Shared system message

You are an experienced essay rater. You assign a single holistic score to a student essay based on its overall quality: development of ideas, organization, coherence, and language use. You output only a score, as instructed.

## Experiment controls

- Models: gpt-5-mini, gpt-5-nano
- Repeats: 3
- Requested temperature: 0.0
- Temperature sent to API: False
- API temperature mode: omitted_api_default
- Reasoning effort: minimal
- Active new conditions: C1, C2, C3
- Official prompt available: True
- Official rubric available: True

## Anchor IDs and scores

- essay_id=449, human_score=2
- essay_id=455, human_score=4
- essay_id=1442, human_score=6
- essay_id=102, human_score=8
- essay_id=997, human_score=10
- essay_id=225, human_score=12

## C1 — question + official rubric

1. Shared system message.
2. Exact official writing task loaded from `set1_prompt_and_rubric.md`.
3. Exact official 1–6 rubric loaded from that file.
4. Combined-scale mapping note: rubric levels 1–6 map to 2,4,6,8,10,12;
   odd scores represent performance between adjacent levels.
5. Target essay.
6. JSON-only score contract for the locked 2–12 scale.

## C2 — question + six held-out anchors

1. Shared system message.
2. Exact official writing task loaded from `set1_prompt_and_rubric.md`.
3. Six anchor blocks in the format `Essay: """..."""` followed by `Score: N`.
4. Target essay.
5. JSON-only score contract for the locked 2–12 scale.

## C3 — question + official rubric + six held-out anchors

C3 combines all C1 and C2 prompt components, followed by the same target essay and
JSON-only output contract.

## Output contract

Return your answer as JSON only, with no extra text, in exactly this format:
{"score": <integer between 2 and 12>}

The full prompt differs by target essay. Every exact prompt is recoverable from the
fixed materials file, anchors CSV, target essay in `pilot_set1.csv`, condition, and the
logged SHA-256 `prompt_hash`.
