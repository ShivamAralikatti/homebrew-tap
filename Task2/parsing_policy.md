# Parsing Policy for Baseline LLM Essay Scoring

Task: Baseline scoring for ASAP-AES essay set 1.

Score scale: 2 to 12, integer only.

Locked parsing rules:

1. First, try to parse the model response as JSON and read the `score` field.
2. If JSON parsing fails, apply a fallback regex and extract the first numeric value whose rounded value falls inside the legal score range.
3. If the extracted value is non-integer, preserve the raw numeric value in `parsed_score_raw`, and convert it to `parsed_score` using round-half-up rounding.
4. If the score is outside the legal range, mark `parse_ok = False`. Do not clip silently.
5. If no valid score can be parsed, mark `parse_ok = False`, set `parsed_score = null`, and keep the full raw response.
6. Always log the raw model response, even when parsing succeeds.
7. The parsed score is a derived convenience field. The raw response is the evidence.

Rounding rule:

- 4.5 becomes 5.
- 4.49 becomes 4.
- 8.5 becomes 9.

Out-of-range rule:

- If the model returns 15 on a 2–12 scale, it is marked as a parse failure.
- The value is not clipped to 12.

Date generated: 2026-06-16T13:57:30.688753+00:00
