#!/usr/bin/env python3
"""
Task 4 — Settle the Model: Scale C2 on Set 1 + Add Flagship GPT-5

Expected layout:

LLM_AES_ATK/
├── asap-aes/training_set_rel3.tsv     # or training_set_rel3.tsv in project root
├── Task2/
│   └── pilot_set1.csv
├── Task3/
│   ├── anchors_set1.csv
│   ├── set1_prompt_and_rubric.md
│   ├── prompt_manifest.json           # optional, used to verify exact C2 identity
│   └── task3_cache.sqlite             # reused intentionally
└── Task4/
    └── task4_scale_c2_set1.py

The script:
1. Creates/reuses a fixed 150-essay Set 1 evaluation sample.
2. Excludes the six locked Task 3 anchors.
3. Uses the exact Task 3 C2 recipe: official question + six anchors + JSON contract.
4. Scores 150 essays with gpt-5-mini, gpt-5-nano, and gpt-5, three repeats each.
5. Reuses the Task 3 SQLite cache when prompt hashes match.
6. Computes repeat-wise QWK, rounded-mean QWK, and a 1,000-draw bootstrap CI.
7. Exports calibration, distribution, determinism, latency, anomaly, token, and cost reports.

API key:
- Read only from OPENAI_API_KEY.
- Never printed, logged, or hard-coded.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import time
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openai import (
    AsyncOpenAI,
    APIConnectionError,
    APIError,
    APITimeoutError,
    BadRequestError,
    RateLimitError,
)
from sklearn.metrics import cohen_kappa_score


# =============================================================================
# Paths and locked Task 4 configuration
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TASK2_DIR = PROJECT_ROOT / "Task2"
TASK3_DIR = PROJECT_ROOT / "Task3"
TASK4_DIR = SCRIPT_DIR


def resolve_dataset_path() -> Path:
    candidates = [
        PROJECT_ROOT / "asap-aes" / "training_set_rel3.tsv",
        PROJECT_ROOT / "training_set_rel3.tsv",
    ]
    for path in candidates:
        if path.exists():
            return path
    # Return the preferred path so the error message is concrete.
    return candidates[0]


DATA_PATH = resolve_dataset_path()
PILOT_PATH = TASK2_DIR / "pilot_set1.csv"
ANCHORS_PATH = TASK3_DIR / "anchors_set1.csv"
MATERIALS_PATH = TASK3_DIR / "set1_prompt_and_rubric.md"
TASK3_PROMPT_MANIFEST_PATH = TASK3_DIR / "prompt_manifest.json"

# Intentionally reuse Task 3's cache. Exact Task 3 C2 rows can therefore be reused
# when an old pilot essay appears in the new evaluation sample.
CACHE_PATH = TASK3_DIR / "task3_cache.sqlite"

EVAL_PATH = TASK4_DIR / "eval_set1_150.csv"
EVAL_COUNTS_PATH = TASK4_DIR / "eval_set1_150_counts.csv"
DISJOINTNESS_PATH = TASK4_DIR / "eval_set1_150_disjointness.txt"
PROMPT_TEMPLATE_PATH = TASK4_DIR / "task4_exact_C2_prompt_template.md"
RUN_MANIFEST_PATH = TASK4_DIR / "task4_run_manifest.json"
CALL_LOG_PATH = TASK4_DIR / "task4_set1_C2_call_log.csv"
QWK_REPEAT_PATH = TASK4_DIR / "task4_qwk_by_repeat.csv"
COMPARISON_PATH = TASK4_DIR / "task4_model_comparison.csv"
BOOTSTRAP_DRAWS_PATH = TASK4_DIR / "task4_bootstrap_qwk_draws.csv"
PAIRWISE_CI_PATH = TASK4_DIR / "task4_pairwise_ci_overlap.csv"
PER_ESSAY_PATH = TASK4_DIR / "task4_per_essay_model_scores.csv"
DISTRIBUTION_PATH = TASK4_DIR / "task4_score_distribution.csv"
DETERMINISM_PATH = TASK4_DIR / "task4_determinism.csv"
TOKEN_COST_PATH = TASK4_DIR / "task4_token_cost_summary.csv"
LATENCY_PATH = TASK4_DIR / "task4_latency_summary.csv"
ANOMALIES_PATH = TASK4_DIR / "task4_anomalies.csv"
DECISION_PATH = TASK4_DIR / "task4_plain_language_decision.txt"

ESSAY_SET = 1
SCORE_COLUMN = "domain1_score"
SCORE_MIN = 2
SCORE_MAX = 12
CONDITION = "C2"

LOCKED_ANCHOR_IDS = [449, 455, 1442, 102, 997, 225]
LOCKED_ANCHOR_SCORES = [2, 4, 6, 8, 10, 12]

MODELS = ["gpt-5-mini", "gpt-5-nano", "gpt-5"]
REPEATS = 3
EVAL_SIZE = 150
GROUP_TARGET = 50
BOOTSTRAP_ITERATIONS = int(os.getenv("TASK4_BOOTSTRAP_ITERATIONS", "1000"))
RANDOM_SEED = int(os.getenv("TASK4_RANDOM_SEED", "42"))
CONCURRENCY = int(os.getenv("TASK4_CONCURRENCY", "2"))
MAX_RETRIES = int(os.getenv("TASK4_MAX_RETRIES", "6"))
MAX_OUTPUT_TOKENS = int(os.getenv("TASK4_MAX_OUTPUT_TOKENS", "300"))
REASONING_EFFORT = "minimal"
REQUESTED_TEMPERATURE = 0.0
SEND_TEMPERATURE_TO_API = False
API_TEMPERATURE_MODE = "omitted_api_default"

# Official OpenAI listed text-token prices, USD per 1M tokens, checked 2026-06-18.
# These are estimates because billing details and price schedules can change.
MODEL_PRICING_USD_PER_MILLION = {
    "gpt-5": {"input": 1.25, "cached_input": 0.125, "output": 10.00},
    "gpt-5-mini": {"input": 0.25, "cached_input": 0.025, "output": 2.00},
    "gpt-5-nano": {"input": 0.05, "cached_input": 0.005, "output": 0.40},
}
PRICING_CHECKED_DATE = "2026-06-18"

SYSTEM_MESSAGE = (
    "You are an experienced essay rater. You assign a single holistic score to a "
    "student essay based on its overall quality: development of ideas, organization, "
    "coherence, and language use. You output only a score, as instructed."
)

BASE_OUTPUT_CONTRACT = """Return your answer as JSON only, with no extra text, in exactly this format:
{{\"score\": <integer between {score_min} and {score_max}>}}"""

PROMPT_START = "## Official writing prompt"
RUBRIC_START = "## Official 1–6 holistic rubric"


# =============================================================================
# General utilities
# =============================================================================


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_file(path: Path, purpose: str) -> Path:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Missing {purpose}: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Expected a regular file for {purpose}: {path}")
    return path


def word_count(text: Any) -> int:
    if pd.isna(text):
        return 0
    return len(re.findall(r"\S+", str(text)))


def round_half_up(value: Any) -> int:
    return int(Decimal(str(value)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def score_group(score: int) -> str:
    if 2 <= score <= 5:
        return "low"
    if 6 <= score <= 8:
        return "mid"
    if 9 <= score <= 12:
        return "high"
    raise ValueError(f"Score {score} is outside the locked Set 1 scale 2–12")


def safe_qwk(human: pd.Series | np.ndarray, predicted: pd.Series | np.ndarray) -> float:
    human_arr = np.asarray(human, dtype=int)
    pred_arr = np.asarray(predicted, dtype=int)
    if len(human_arr) < 2 or len(pred_arr) < 2:
        return math.nan
    if len(human_arr) != len(pred_arr):
        raise ValueError("QWK arrays have different lengths")
    try:
        value = cohen_kappa_score(human_arr, pred_arr, weights="quadratic")
        return float(value) if value is not None else math.nan
    except Exception:
        return math.nan


def percentile_or_nan(values: list[float], percentile: float) -> float:
    finite = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if finite.size == 0:
        return math.nan
    return float(np.percentile(finite, percentile))


# =============================================================================
# Load official task, dataset, anchors, and pilot
# =============================================================================


def load_official_prompt() -> str:
    path = ensure_file(MATERIALS_PATH, "Task 3 official prompt/rubric markdown")
    text = path.read_text(encoding="utf-8")
    if "[PASTE" in text.upper() or "TODO" in text.upper():
        raise ValueError(f"{path} still contains template placeholder text")

    match = re.search(
        rf"{re.escape(PROMPT_START)}\s*(.*?)(?={re.escape(RUBRIC_START)})",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not match:
        raise ValueError(
            f"Could not find '{PROMPT_START}' before '{RUBRIC_START}' in {path}"
        )
    prompt = match.group(1).strip()
    if len(prompt.split()) < 20:
        raise ValueError("Official Set 1 writing prompt appears too short")
    return prompt


def load_dataset() -> pd.DataFrame:
    path = ensure_file(DATA_PATH, "ASAP-AES training set")
    df = pd.read_csv(path, sep="\t", encoding="latin-1", low_memory=False)
    required = {"essay_id", "essay_set", "essay", SCORE_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    df = df[df["essay_set"] == ESSAY_SET].copy()
    df["essay_id"] = pd.to_numeric(df["essay_id"], errors="raise").astype(int)
    df["human_score"] = pd.to_numeric(df[SCORE_COLUMN], errors="raise").astype(int)
    df["score_group"] = df["human_score"].apply(score_group)
    df["essay_text"] = df["essay"].astype(str)
    df["word_len"] = df["essay_text"].apply(word_count)

    if df["essay_id"].duplicated().any():
        raise ValueError("Set 1 dataset contains duplicate essay IDs")
    if not df["human_score"].between(SCORE_MIN, SCORE_MAX).all():
        bad = df.loc[~df["human_score"].between(SCORE_MIN, SCORE_MAX), [
            "essay_id", "human_score"
        ]]
        raise ValueError(f"Out-of-range Set 1 scores found:\n{bad.head(20)}")
    return df


def load_anchors(dataset: pd.DataFrame) -> pd.DataFrame:
    path = ensure_file(ANCHORS_PATH, "Task 3 anchors CSV")
    anchors = pd.read_csv(path)
    required = {"essay_id", "human_score", "essay_text"}
    missing = required - set(anchors.columns)
    if missing:
        raise ValueError(f"Anchor CSV missing columns: {sorted(missing)}")

    anchors = anchors.copy()
    anchors["essay_id"] = pd.to_numeric(anchors["essay_id"], errors="raise").astype(int)
    anchors["human_score"] = pd.to_numeric(
        anchors["human_score"], errors="raise"
    ).astype(int)
    anchors["essay_text"] = anchors["essay_text"].astype(str)

    if len(anchors) != 6:
        raise ValueError(f"Expected 6 anchors, found {len(anchors)}")
    if anchors["essay_id"].duplicated().any():
        raise ValueError("Anchor CSV contains duplicate essay IDs")

    observed_ids = set(anchors["essay_id"].tolist())
    expected_ids = set(LOCKED_ANCHOR_IDS)
    if observed_ids != expected_ids:
        raise ValueError(
            "Anchor IDs differ from the locked Task 4 set. "
            f"Expected {sorted(expected_ids)}, found {sorted(observed_ids)}"
        )

    score_by_id = anchors.set_index("essay_id")["human_score"].to_dict()
    expected_score_by_id = dict(zip(LOCKED_ANCHOR_IDS, LOCKED_ANCHOR_SCORES))
    if score_by_id != expected_score_by_id:
        raise ValueError(
            "Anchor ID/score mapping differs from Task 3. "
            f"Expected {expected_score_by_id}, found {score_by_id}"
        )

    dataset_text = dataset.set_index("essay_id")["essay_text"].to_dict()
    for row in anchors.itertuples(index=False):
        if row.essay_id not in dataset_text:
            raise ValueError(f"Anchor essay_id {row.essay_id} not found in Set 1")
        if str(row.essay_text) != str(dataset_text[row.essay_id]):
            raise ValueError(
                f"Anchor text for essay_id {row.essay_id} does not exactly match the dataset"
            )

    return anchors.sort_values(["human_score", "essay_id"]).reset_index(drop=True)


def load_pilot_ids() -> set[int]:
    if not PILOT_PATH.exists():
        return set()
    pilot = pd.read_csv(PILOT_PATH)
    if "essay_id" not in pilot.columns:
        raise ValueError(f"{PILOT_PATH} has no essay_id column")
    return set(pd.to_numeric(pilot["essay_id"], errors="raise").astype(int))


# =============================================================================
# Build the fixed, balanced 150-essay evaluation sample
# =============================================================================


def balanced_sample_within_band(
    band_df: pd.DataFrame,
    group_name: str,
    total: int,
    seed: int,
) -> pd.DataFrame:
    """
    Select approximately equal counts from each exact score inside a band.
    Any score-level shortage is filled from remaining essays in the same band.
    """
    score_values = sorted(band_df["human_score"].unique().tolist())
    if len(band_df) < total:
        raise ValueError(
            f"Not enough non-anchor essays in {group_name}: need {total}, have {len(band_df)}"
        )

    base = total // len(score_values)
    remainder = total % len(score_values)
    quotas = {
        score: base + (1 if idx < remainder else 0)
        for idx, score in enumerate(score_values)
    }

    selected_parts: list[pd.DataFrame] = []
    selected_ids: set[int] = set()
    deficit = 0

    for score in score_values:
        candidates = band_df[band_df["human_score"] == score].copy()
        requested = quotas[score]
        take = min(requested, len(candidates))
        if take:
            sampled = candidates.sample(n=take, random_state=seed + score * 101)
            selected_parts.append(sampled)
            selected_ids.update(sampled["essay_id"].astype(int).tolist())
        deficit += requested - take

    selected = pd.concat(selected_parts, ignore_index=False) if selected_parts else band_df.iloc[0:0]

    if deficit:
        remaining = band_df[~band_df["essay_id"].isin(selected_ids)]
        fill = remaining.sample(n=deficit, random_state=seed + 999)
        selected = pd.concat([selected, fill], ignore_index=False)

    if len(selected) != total:
        raise RuntimeError(
            f"Balanced sampling failed for {group_name}: expected {total}, got {len(selected)}"
        )
    if selected["essay_id"].duplicated().any():
        raise RuntimeError(f"Duplicate IDs selected in {group_name}")
    return selected


def validate_eval_sample(
    eval_df: pd.DataFrame,
    dataset: pd.DataFrame,
    anchor_ids: set[int],
) -> pd.DataFrame:
    required = {"essay_id", "human_score", "score_group", "essay_text"}
    missing = required - set(eval_df.columns)
    if missing:
        raise ValueError(f"Existing eval sample missing columns: {sorted(missing)}")

    eval_df = eval_df[list(required)].copy()
    # Restore a predictable column order because set ordering is not stable.
    eval_df = eval_df[["essay_id", "human_score", "score_group", "essay_text"]]
    eval_df["essay_id"] = pd.to_numeric(eval_df["essay_id"], errors="raise").astype(int)
    eval_df["human_score"] = pd.to_numeric(
        eval_df["human_score"], errors="raise"
    ).astype(int)
    eval_df["score_group"] = eval_df["score_group"].astype(str)
    eval_df["essay_text"] = eval_df["essay_text"].astype(str)

    if len(eval_df) != EVAL_SIZE:
        raise ValueError(f"Expected {EVAL_SIZE} eval essays, found {len(eval_df)}")
    if eval_df["essay_id"].duplicated().any():
        raise ValueError("Evaluation sample contains duplicate essay IDs")

    overlap = set(eval_df["essay_id"]) & anchor_ids
    if overlap:
        raise ValueError(f"Anchor leakage in evaluation sample: {sorted(overlap)}")

    expected_groups = eval_df["human_score"].apply(score_group)
    mismatch = expected_groups != eval_df["score_group"]
    if mismatch.any():
        raise ValueError(
            "Existing evaluation sample has incorrect score_group labels:\n"
            + eval_df.loc[mismatch, ["essay_id", "human_score", "score_group"]]
            .head(20)
            .to_string(index=False)
        )

    group_counts = eval_df["score_group"].value_counts().to_dict()
    expected_counts = {"low": GROUP_TARGET, "mid": GROUP_TARGET, "high": GROUP_TARGET}
    if group_counts != expected_counts:
        raise ValueError(
            f"Expected equal band counts {expected_counts}, found {group_counts}"
        )

    data_lookup = dataset.set_index("essay_id")[["human_score", "essay_text"]]
    missing_ids = sorted(set(eval_df["essay_id"]) - set(data_lookup.index))
    if missing_ids:
        raise ValueError(f"Eval IDs missing from dataset: {missing_ids[:20]}")

    for row in eval_df.itertuples(index=False):
        drow = data_lookup.loc[row.essay_id]
        if int(drow["human_score"]) != int(row.human_score):
            raise ValueError(f"Human score mismatch for essay_id {row.essay_id}")
        if str(drow["essay_text"]) != str(row.essay_text):
            raise ValueError(f"Essay text mismatch for essay_id {row.essay_id}")

    return eval_df.sort_values(
        ["score_group", "human_score", "essay_id"],
        key=lambda s: s.map({"low": 0, "mid": 1, "high": 2})
        if s.name == "score_group" else s,
    ).reset_index(drop=True)


def create_or_validate_eval_sample(
    dataset: pd.DataFrame,
    anchors: pd.DataFrame,
    regenerate: bool,
) -> pd.DataFrame:
    anchor_ids = set(anchors["essay_id"].astype(int))

    if EVAL_PATH.exists() and not regenerate:
        eval_df = pd.read_csv(EVAL_PATH)
        return validate_eval_sample(eval_df, dataset, anchor_ids)

    eligible = dataset[~dataset["essay_id"].isin(anchor_ids)].copy()
    parts = []
    for offset, group_name in enumerate(["low", "mid", "high"]):
        band = eligible[eligible["score_group"] == group_name].copy()
        part = balanced_sample_within_band(
            band_df=band,
            group_name=group_name,
            total=GROUP_TARGET,
            seed=RANDOM_SEED + offset * 10_000,
        )
        parts.append(part)

    eval_df = pd.concat(parts, ignore_index=True)
    eval_df = eval_df[["essay_id", "human_score", "score_group", "essay_text"]]
    eval_df = validate_eval_sample(eval_df, dataset, anchor_ids)
    eval_df.to_csv(EVAL_PATH, index=False)
    return eval_df


def write_eval_reports(eval_df: pd.DataFrame, anchors: pd.DataFrame) -> None:
    pilot_ids = load_pilot_ids()
    eval_ids = set(eval_df["essay_id"].astype(int))
    anchor_ids = set(anchors["essay_id"].astype(int))
    pilot_overlap = sorted(eval_ids & pilot_ids)
    anchor_overlap = sorted(eval_ids & anchor_ids)

    group_counts = (
        eval_df.groupby("score_group", as_index=False)
        .agg(n=("essay_id", "count"), mean_human_score=("human_score", "mean"))
    )
    group_counts["count_type"] = "band"
    group_counts["human_score"] = pd.NA

    exact_counts = (
        eval_df.groupby(["score_group", "human_score"], as_index=False)
        .agg(n=("essay_id", "count"))
    )
    exact_counts["count_type"] = "exact_score"
    exact_counts["mean_human_score"] = exact_counts["human_score"].astype(float)

    counts = pd.concat(
        [
            group_counts[["count_type", "score_group", "human_score", "n", "mean_human_score"]],
            exact_counts[["count_type", "score_group", "human_score", "n", "mean_human_score"]],
        ],
        ignore_index=True,
    )
    counts.to_csv(EVAL_COUNTS_PATH, index=False)

    lines = [
        f"Generated: {utc_now_iso()}",
        f"Evaluation sample: {EVAL_PATH.resolve()}",
        f"Total essays: {len(eval_df)}",
        f"Locked anchor IDs: {sorted(anchor_ids)}",
        f"Anchor overlap: {anchor_overlap if anchor_overlap else 'None'}",
        f"Old Task 2 pilot overlap count: {len(pilot_overlap)}",
        f"Old Task 2 pilot overlap IDs: {pilot_overlap if pilot_overlap else 'None'}",
        "",
        "Band counts:",
        eval_df["score_group"].value_counts().reindex(["low", "mid", "high"]).to_string(),
        "",
        "Exact score counts:",
        eval_df["human_score"].value_counts().sort_index().to_string(),
    ]
    DISJOINTNESS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# Exact Task 3 C2 prompt construction and identity validation
# =============================================================================


def format_anchors(anchors: pd.DataFrame) -> str:
    blocks: list[str] = []
    for row in anchors.sort_values(["human_score", "essay_id"]).itertuples(index=False):
        blocks.append(
            f'Anchor example\nEssay: """\n{row.essay_text}\n"""\n'
            f"Score: {int(row.human_score)}"
        )
    return "\n\n".join(blocks)


def build_c2_user_prompt(
    target_essay: str,
    official_prompt: str,
    anchors: pd.DataFrame,
) -> str:
    # This is copied exactly from Task 3's build_user_prompt(..., condition="C2").
    sections = [
        "Score the target student essay for the writing task below.",
        f"WRITING TASK:\n{official_prompt}",
        (
            "Use the following held-out scored essays as calibration anchors. "
            "Their scores are the final combined human scores on the 2–12 scale."
        ),
        format_anchors(anchors),
        (
            f"Score the target essay on the integer scale from {SCORE_MIN} to {SCORE_MAX}, "
            f"where {SCORE_MIN} is weakest and {SCORE_MAX} is strongest."
        ),
        BASE_OUTPUT_CONTRACT.format(score_min=SCORE_MIN, score_max=SCORE_MAX),
        f'TARGET ESSAY:\n"""\n{target_essay}\n"""',
    ]
    return "\n\n".join(sections)


def validate_prompt_identity_against_task3(
    official_prompt: str,
    anchors: pd.DataFrame,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "task3_manifest_available": TASK3_PROMPT_MANIFEST_PATH.exists(),
        "c2_manifest_rows_checked": 0,
        "c2_prompt_hash_matches": 0,
        "c2_prompt_hash_mismatches": [],
    }
    if not TASK3_PROMPT_MANIFEST_PATH.exists() or not PILOT_PATH.exists():
        return result

    manifest = json.loads(TASK3_PROMPT_MANIFEST_PATH.read_text(encoding="utf-8"))
    pilot = pd.read_csv(PILOT_PATH)
    if not {"essay_id", "essay"}.issubset(pilot.columns):
        return result
    essay_lookup = dict(zip(pilot["essay_id"].astype(int), pilot["essay"].astype(str)))

    c2_rows = [x for x in manifest if x.get("condition") == "C2"]
    for item in c2_rows:
        essay_id = int(item["essay_id"])
        if essay_id not in essay_lookup:
            continue
        user_prompt = build_c2_user_prompt(essay_lookup[essay_id], official_prompt, anchors)
        observed_hash = sha256_text(SYSTEM_MESSAGE + "\n\n" + user_prompt)
        expected_hash = str(item["prompt_hash"])
        result["c2_manifest_rows_checked"] += 1
        if observed_hash == expected_hash:
            result["c2_prompt_hash_matches"] += 1
        else:
            result["c2_prompt_hash_mismatches"].append({
                "essay_id": essay_id,
                "expected": expected_hash,
                "observed": observed_hash,
            })

    if result["c2_prompt_hash_mismatches"]:
        raise ValueError(
            "Task 4 C2 prompt does not match Task 3 prompt hashes. "
            f"Mismatches: {result['c2_prompt_hash_mismatches'][:3]}"
        )
    return result


def write_prompt_template(official_prompt: str, anchors: pd.DataFrame) -> None:
    template_prompt = build_c2_user_prompt(
        target_essay="{TARGET_ESSAY_TEXT}",
        official_prompt=official_prompt,
        anchors=anchors,
    )
    text = f"""# Task 4 exact C2 prompt

Generated: {utc_now_iso()}

## System message

{SYSTEM_MESSAGE}

## User-message template

{template_prompt}

## Locked controls

- Condition: C2
- Models: {', '.join(MODELS)}
- Repeats: {REPEATS}
- Requested temperature: {REQUESTED_TEMPERATURE}
- Temperature sent: {SEND_TEMPERATURE_TO_API}
- API temperature mode: {API_TEMPERATURE_MODE}
- Reasoning effort: {REASONING_EFFORT}
- Score scale: {SCORE_MIN}–{SCORE_MAX}
"""
    PROMPT_TEMPLATE_PATH.write_text(text, encoding="utf-8")


# =============================================================================
# Parsing policy — kept aligned with Tasks 2 and 3
# =============================================================================


def extract_first_number_in_range(text: str, lo: int, hi: int) -> float | None:
    if text is None:
        return None
    for match in re.findall(r"-?\d+(?:\.\d+)?", str(text)):
        try:
            raw = float(match)
            rounded = round_half_up(raw)
            if lo <= rounded <= hi:
                return raw
        except (TypeError, ValueError):
            continue
    return None


def parse_score(raw_text: str | None, lo: int, hi: int) -> dict[str, Any]:
    result = {
        "parse_ok": False,
        "parsed_score": None,
        "parsed_score_raw": None,
        "parse_method": None,
        "was_rounded": False,
        "parse_error": None,
    }

    if raw_text is None or str(raw_text).strip() == "":
        result["parse_error"] = "empty_response"
        return result

    text = str(raw_text).strip()
    try:
        obj = json.loads(text)
        if not isinstance(obj, dict) or "score" not in obj:
            raise ValueError("JSON has no score field")
        value = obj["score"]
        if isinstance(value, bool):
            raise ValueError("Boolean is not a score")
        if isinstance(value, (int, float)):
            raw = float(value)
        elif isinstance(value, str):
            numeric_match = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*", value)
            if not numeric_match:
                raise ValueError("JSON score string is not purely numeric")
            raw = float(numeric_match.group(1))
        else:
            raise ValueError(f"Unsupported JSON score type: {type(value).__name__}")

        rounded = round_half_up(raw)
        result["parsed_score_raw"] = raw
        result["was_rounded"] = not raw.is_integer()
        if not (lo <= rounded <= hi):
            result["parse_error"] = f"json_score_out_of_range_raw={raw}, rounded={rounded}"
            return result
        result.update({
            "parse_ok": True,
            "parsed_score": rounded,
            "parse_method": "json",
        })
        return result
    except Exception as exc:
        json_error = str(exc)

    raw = extract_first_number_in_range(text, lo, hi)
    if raw is None:
        result["parse_error"] = "json_failed_and_no_in_range_number_found: " + json_error
        return result

    rounded = round_half_up(raw)
    result.update({
        "parse_ok": True,
        "parsed_score": rounded,
        "parsed_score_raw": raw,
        "parse_method": "regex",
        "was_rounded": not raw.is_integer(),
    })
    return result


# =============================================================================
# Task 3-compatible SQLite cache, extended with Task 4 diagnostics
# =============================================================================

CORE_CACHE_COLUMNS = [
    "cache_key", "condition", "essay_id", "human_score", "score_group",
    "model", "model_version", "requested_temperature",
    "temperature_sent_to_api", "api_reported_temperature", "repeat_index",
    "prompt_hash", "full_raw_response_text", "parsed_score",
    "parsed_score_raw", "parse_ok", "parse_method", "was_rounded",
    "parse_error", "timestamp", "prompt_tokens", "completion_tokens",
    "total_tokens", "response_id", "response_status",
    "incomplete_details_json", "error_type", "error_message",
]

EXTRA_CACHE_COLUMNS = [
    "cached_prompt_tokens", "reasoning_tokens", "latency_seconds",
    "attempts_used", "refusal_detected", "estimated_cost_usd",
    "reasoning_effort", "api_temperature_mode",
]

CACHE_COLUMNS = CORE_CACHE_COLUMNS + EXTRA_CACHE_COLUMNS

SQL_TYPES = {
    "cached_prompt_tokens": "INTEGER",
    "reasoning_tokens": "INTEGER",
    "latency_seconds": "REAL",
    "attempts_used": "INTEGER",
    "refusal_detected": "INTEGER",
    "estimated_cost_usd": "REAL",
    "reasoning_effort": "TEXT",
    "api_temperature_mode": "TEXT",
}


def connect_db() -> sqlite3.Connection:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(CACHE_PATH, timeout=60)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    with connect_db() as con:
        con.execute("""
        CREATE TABLE IF NOT EXISTS api_results (
            cache_key TEXT PRIMARY KEY,
            condition TEXT NOT NULL,
            essay_id INTEGER NOT NULL,
            human_score INTEGER,
            score_group TEXT,
            model TEXT NOT NULL,
            model_version TEXT,
            requested_temperature REAL,
            temperature_sent_to_api INTEGER,
            api_reported_temperature REAL,
            repeat_index INTEGER NOT NULL,
            prompt_hash TEXT NOT NULL,
            full_raw_response_text TEXT,
            parsed_score INTEGER,
            parsed_score_raw REAL,
            parse_ok INTEGER,
            parse_method TEXT,
            was_rounded INTEGER,
            parse_error TEXT,
            timestamp TEXT,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            total_tokens INTEGER,
            response_id TEXT,
            response_status TEXT,
            incomplete_details_json TEXT,
            error_type TEXT,
            error_message TEXT
        )
        """)
        existing = {
            row[1] for row in con.execute("PRAGMA table_info(api_results)").fetchall()
        }
        for column in EXTRA_CACHE_COLUMNS:
            if column not in existing:
                con.execute(
                    f"ALTER TABLE api_results ADD COLUMN {column} {SQL_TYPES[column]}"
                )
        con.commit()


def make_cache_key(
    model: str,
    prompt_hash: str,
    essay_id: int,
    repeat_index: int,
) -> str:
    # Exact Task 3 cache-key construction.
    raw = "|".join([
        CONDITION,
        model,
        prompt_hash,
        str(essay_id),
        str(REQUESTED_TEMPERATURE),
        API_TEMPERATURE_MODE,
        str(repeat_index),
    ])
    return sha256_text(raw)


def get_any_cached_row(cache_key: str) -> dict[str, Any] | None:
    """Return any cache row, including a terminal API-error row."""
    with connect_db() as con:
        row = con.execute(
            "SELECT * FROM api_results WHERE cache_key = ?", (cache_key,)
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    for column in EXTRA_CACHE_COLUMNS:
        result.setdefault(column, None)
    result["from_cache"] = True
    return result


def get_cached_result(cache_key: str) -> dict[str, Any] | None:
    result = get_any_cached_row(cache_key)
    if result is None:
        return None
    # Reuse model outputs, including parse failures. Do not reuse pure API errors;
    # a later full run should retry those requests.
    if result.get("response_id") or result.get("full_raw_response_text") is not None:
        return result
    return None


def upsert_cache(row: dict[str, Any]) -> None:
    bool_columns = {
        "temperature_sent_to_api", "parse_ok", "was_rounded", "refusal_detected"
    }
    values: list[Any] = []
    for column in CACHE_COLUMNS:
        value = row.get(column)
        if column in bool_columns:
            value = None if value is None else int(bool(value))
        values.append(value)

    placeholders = ",".join(["?"] * len(CACHE_COLUMNS))
    with connect_db() as con:
        con.execute(
            f"INSERT OR REPLACE INTO api_results ({','.join(CACHE_COLUMNS)}) "
            f"VALUES ({placeholders})",
            values,
        )
        con.commit()


# =============================================================================
# OpenAI response, usage, cost, and API-call helpers
# =============================================================================


def get_response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text is not None:
        return str(output_text)
    chunks: list[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text is not None:
                chunks.append(str(text))
    return "\n".join(chunks).strip()


def get_usage(response: Any) -> dict[str, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "cached_prompt_tokens": None,
            "reasoning_tokens": None,
        }

    input_details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    return {
        "prompt_tokens": getattr(usage, "input_tokens", None),
        "completion_tokens": getattr(usage, "output_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "cached_prompt_tokens": getattr(input_details, "cached_tokens", None)
        if input_details is not None else None,
        "reasoning_tokens": getattr(output_details, "reasoning_tokens", None)
        if output_details is not None else None,
    }


def estimate_call_cost_usd(
    model: str,
    prompt_tokens: int | None,
    cached_prompt_tokens: int | None,
    completion_tokens: int | None,
) -> float | None:
    if prompt_tokens is None or completion_tokens is None:
        return None
    price = MODEL_PRICING_USD_PER_MILLION.get(model)
    if price is None:
        return None
    cached = max(0, int(cached_prompt_tokens or 0))
    input_total = int(prompt_tokens)
    uncached = max(0, input_total - cached)
    return (
        uncached * price["input"]
        + cached * price["cached_input"]
        + int(completion_tokens) * price["output"]
    ) / 1_000_000


def detect_refusal(response: Any, raw_text: str) -> bool:
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            if getattr(content, "type", None) == "refusal":
                return True
    lower = (raw_text or "").lower()
    markers = [
        "i can’t assist", "i can't assist", "i’m unable to", "i'm unable to",
        "cannot comply", "can't comply", "cannot provide",
    ]
    return any(marker in lower for marker in markers)


def build_error_row(
    *,
    cache_key: str,
    essay_id: int,
    human_score: int,
    group: str,
    model: str,
    repeat_index: int,
    prompt_hash: str,
    exc: Exception,
    parse_error: str,
    attempts_used: int,
    latency_seconds: float | None,
) -> dict[str, Any]:
    return {
        "cache_key": cache_key,
        "condition": CONDITION,
        "essay_id": essay_id,
        "human_score": human_score,
        "score_group": group,
        "model": model,
        "model_version": None,
        "requested_temperature": REQUESTED_TEMPERATURE,
        "temperature_sent_to_api": SEND_TEMPERATURE_TO_API,
        "api_reported_temperature": None,
        "repeat_index": repeat_index,
        "prompt_hash": prompt_hash,
        "full_raw_response_text": None,
        "parsed_score": None,
        "parsed_score_raw": None,
        "parse_ok": False,
        "parse_method": None,
        "was_rounded": False,
        "parse_error": parse_error,
        "timestamp": utc_now_iso(),
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "response_id": None,
        "response_status": None,
        "incomplete_details_json": None,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "cached_prompt_tokens": None,
        "reasoning_tokens": None,
        "latency_seconds": latency_seconds,
        "attempts_used": attempts_used,
        "refusal_detected": False,
        "estimated_cost_usd": None,
        "reasoning_effort": REASONING_EFFORT,
        "api_temperature_mode": API_TEMPERATURE_MODE,
        "from_cache": False,
    }


async def call_one(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    *,
    essay_id: int,
    human_score: int,
    group: str,
    model: str,
    repeat_index: int,
    user_prompt: str,
) -> dict[str, Any]:
    full_prompt = SYSTEM_MESSAGE + "\n\n" + user_prompt
    prompt_hash = sha256_text(full_prompt)
    cache_key = make_cache_key(model, prompt_hash, essay_id, repeat_index)

    cached = get_cached_result(cache_key)
    if cached is not None:
        # Fill derived fields for legacy Task 3 rows without changing their evidence.
        if cached.get("estimated_cost_usd") is None:
            cached["estimated_cost_usd"] = estimate_call_cost_usd(
                model,
                cached.get("prompt_tokens"),
                cached.get("cached_prompt_tokens"),
                cached.get("completion_tokens"),
            )
        cached.setdefault("reasoning_effort", REASONING_EFFORT)
        cached.setdefault("api_temperature_mode", API_TEMPERATURE_MODE)
        cached.setdefault("refusal_detected", False)
        return cached

    async with semaphore:
        for attempt in range(1, MAX_RETRIES + 1):
            started = time.perf_counter()
            try:
                response = await client.responses.create(
                    model=model,
                    input=[
                        {"role": "system", "content": SYSTEM_MESSAGE},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                    reasoning={"effort": REASONING_EFFORT},
                    text={"verbosity": "low"},
                )
                latency = time.perf_counter() - started
                raw_text = get_response_text(response)
                parsed = parse_score(raw_text, SCORE_MIN, SCORE_MAX)
                usage = get_usage(response)
                cost = estimate_call_cost_usd(
                    model,
                    usage["prompt_tokens"],
                    usage["cached_prompt_tokens"],
                    usage["completion_tokens"],
                )

                incomplete = getattr(response, "incomplete_details", None)
                if incomplete is not None and hasattr(incomplete, "model_dump"):
                    incomplete = incomplete.model_dump()

                row = {
                    "cache_key": cache_key,
                    "condition": CONDITION,
                    "essay_id": essay_id,
                    "human_score": human_score,
                    "score_group": group,
                    "model": model,
                    "model_version": getattr(response, "model", model),
                    "requested_temperature": REQUESTED_TEMPERATURE,
                    "temperature_sent_to_api": SEND_TEMPERATURE_TO_API,
                    "api_reported_temperature": getattr(response, "temperature", None),
                    "repeat_index": repeat_index,
                    "prompt_hash": prompt_hash,
                    "full_raw_response_text": raw_text,
                    "parsed_score": parsed["parsed_score"],
                    "parsed_score_raw": parsed["parsed_score_raw"],
                    "parse_ok": parsed["parse_ok"],
                    "parse_method": parsed["parse_method"],
                    "was_rounded": parsed["was_rounded"],
                    "parse_error": parsed["parse_error"],
                    "timestamp": utc_now_iso(),
                    **usage,
                    "response_id": getattr(response, "id", None),
                    "response_status": getattr(response, "status", None),
                    "incomplete_details_json": (
                        json.dumps(incomplete, ensure_ascii=False)
                        if incomplete is not None else None
                    ),
                    "error_type": None,
                    "error_message": None,
                    "latency_seconds": latency,
                    "attempts_used": attempt,
                    "refusal_detected": detect_refusal(response, raw_text),
                    "estimated_cost_usd": cost,
                    "reasoning_effort": REASONING_EFFORT,
                    "api_temperature_mode": API_TEMPERATURE_MODE,
                    "from_cache": False,
                }
                upsert_cache(row)
                return row

            except BadRequestError as exc:
                latency = time.perf_counter() - started
                row = build_error_row(
                    cache_key=cache_key,
                    essay_id=essay_id,
                    human_score=human_score,
                    group=group,
                    model=model,
                    repeat_index=repeat_index,
                    prompt_hash=prompt_hash,
                    exc=exc,
                    parse_error="bad_request_no_retry",
                    attempts_used=attempt,
                    latency_seconds=latency,
                )
                upsert_cache(row)
                return row

            except (RateLimitError, APITimeoutError, APIConnectionError, APIError) as exc:
                latency = time.perf_counter() - started
                if attempt == MAX_RETRIES:
                    row = build_error_row(
                        cache_key=cache_key,
                        essay_id=essay_id,
                        human_score=human_score,
                        group=group,
                        model=model,
                        repeat_index=repeat_index,
                        prompt_hash=prompt_hash,
                        exc=exc,
                        parse_error="api_error_after_retries",
                        attempts_used=attempt,
                        latency_seconds=latency,
                    )
                    upsert_cache(row)
                    return row

                sleep_seconds = min(90.0, (2 ** attempt) + random.uniform(0, 1))
                print(
                    f"Retryable error: essay_id={essay_id}, model={model}, "
                    f"repeat={repeat_index}, attempt={attempt}, "
                    f"type={type(exc).__name__}, message={str(exc)[:220]!r}, "
                    f"sleep={sleep_seconds:.2f}s",
                    flush=True,
                )
                await asyncio.sleep(sleep_seconds)

            except Exception as exc:
                latency = time.perf_counter() - started
                row = build_error_row(
                    cache_key=cache_key,
                    essay_id=essay_id,
                    human_score=human_score,
                    group=group,
                    model=model,
                    repeat_index=repeat_index,
                    prompt_hash=prompt_hash,
                    exc=exc,
                    parse_error="non_retryable_error",
                    attempts_used=attempt,
                    latency_seconds=latency,
                )
                upsert_cache(row)
                return row

    raise RuntimeError("Unreachable API-call path")


async def run_scoring(
    eval_df: pd.DataFrame,
    official_prompt: str,
    anchors: pd.DataFrame,
    smoke_test: bool,
) -> pd.DataFrame:
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY is not set")

    client = AsyncOpenAI()
    semaphore = asyncio.Semaphore(CONCURRENCY)
    tasks: list[asyncio.Task] = []

    scoring_rows = eval_df.iloc[:1].copy() if smoke_test else eval_df
    repeat_values = [1] if smoke_test else list(range(1, REPEATS + 1))

    for row in scoring_rows.itertuples(index=False):
        user_prompt = build_c2_user_prompt(str(row.essay_text), official_prompt, anchors)
        for model in MODELS:
            for repeat_index in repeat_values:
                tasks.append(asyncio.create_task(call_one(
                    client,
                    semaphore,
                    essay_id=int(row.essay_id),
                    human_score=int(row.human_score),
                    group=str(row.score_group),
                    model=model,
                    repeat_index=repeat_index,
                    user_prompt=user_prompt,
                )))

    expected = 3 if smoke_test else EVAL_SIZE * len(MODELS) * REPEATS
    if len(tasks) != expected:
        raise RuntimeError(f"Built {len(tasks)} tasks; expected {expected}")
    if len(tasks) > 1350:
        raise RuntimeError(f"Refusing to exceed Task 4 cap: {len(tasks)} calls")

    label = "smoke-test" if smoke_test else "full Task 4"
    print(f"Prepared {len(tasks)} {label} scoring attempts.")
    if not smoke_test:
        print(
            f"Formula: {EVAL_SIZE} essays × {len(MODELS)} models × "
            f"{REPEATS} repeats = {len(tasks)}"
        )

    results: list[dict[str, Any]] = []
    cache_count = 0
    error_count = 0
    for completed, future in enumerate(asyncio.as_completed(tasks), start=1):
        result = await future
        results.append(result)
        cache_count += int(bool(result.get("from_cache")))
        error_count += int(result.get("error_type") is not None)
        if completed % 25 == 0 or completed == len(tasks):
            print(
                f"Progress: {completed}/{len(tasks)} | cache reused={cache_count} | "
                f"API errors={error_count}",
                flush=True,
            )

    return pd.DataFrame(results)


# =============================================================================
# Recover the complete expected call log from cache
# =============================================================================


def collect_expected_rows_from_cache(
    eval_df: pd.DataFrame,
    official_prompt: str,
    anchors: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []

    for row in eval_df.itertuples(index=False):
        user_prompt = build_c2_user_prompt(str(row.essay_text), official_prompt, anchors)
        prompt_hash = sha256_text(SYSTEM_MESSAGE + "\n\n" + user_prompt)
        for model in MODELS:
            for repeat_index in range(1, REPEATS + 1):
                key = make_cache_key(model, prompt_hash, int(row.essay_id), repeat_index)
                cached = get_any_cached_row(key)
                if cached is None:
                    missing.append({
                        "essay_id": int(row.essay_id),
                        "model": model,
                        "repeat_index": repeat_index,
                        "prompt_hash": prompt_hash,
                    })
                else:
                    if cached.get("estimated_cost_usd") is None:
                        cached["estimated_cost_usd"] = estimate_call_cost_usd(
                            model,
                            cached.get("prompt_tokens"),
                            cached.get("cached_prompt_tokens"),
                            cached.get("completion_tokens"),
                        )
                    cached["from_cache"] = True
                    rows.append(cached)

    if missing:
        print(
            f"WARNING: cache is missing {len(missing)} of 1350 expected rows. "
            "Analysis will be partial until the full run is resumed."
        )
        (TASK4_DIR / "task4_missing_calls.json").write_text(
            json.dumps(missing, indent=2), encoding="utf-8"
        )
    return pd.DataFrame(rows)


# =============================================================================
# QWK, bootstrap, calibration, distribution, determinism, cost, and decision
# =============================================================================


def bootstrap_qwk(
    human: np.ndarray,
    predicted: np.ndarray,
    *,
    iterations: int,
    seed: int,
) -> tuple[list[float], float, float]:
    if len(human) != len(predicted):
        raise ValueError("Bootstrap arrays differ in length")
    if len(human) < 2:
        return [], math.nan, math.nan

    rng = np.random.default_rng(seed)
    n = len(human)
    draws: list[float] = []
    for _ in range(iterations):
        idx = rng.integers(0, n, size=n)
        value = safe_qwk(human[idx], predicted[idx])
        if np.isfinite(value):
            draws.append(value)
    return draws, percentile_or_nan(draws, 2.5), percentile_or_nan(draws, 97.5)


def analyze_call_log(log_df: pd.DataFrame) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame,
    pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    if log_df.empty:
        raise ValueError("No Task 4 call rows are available for analysis")

    log = log_df.copy()
    for col in ["parse_ok", "was_rounded", "refusal_detected", "from_cache"]:
        if col not in log.columns:
            log[col] = False
        log[col] = log[col].apply(normalize_bool)
    for col in [
        "parsed_score", "human_score", "repeat_index", "prompt_tokens",
        "completion_tokens", "total_tokens", "cached_prompt_tokens",
        "reasoning_tokens", "latency_seconds", "estimated_cost_usd",
    ]:
        if col not in log.columns:
            log[col] = np.nan
        log[col] = pd.to_numeric(log[col], errors="coerce")

    qwk_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    per_essay_frames: list[pd.DataFrame] = []
    bootstrap_rows: list[dict[str, Any]] = []
    distribution_rows: list[dict[str, Any]] = []
    determinism_rows: list[dict[str, Any]] = []

    for model_index, model in enumerate(MODELS):
        subset = log[log["model"] == model].copy()
        if subset.empty:
            continue

        repeat_qwks: list[float] = []
        repeat_fields: dict[str, Any] = {}
        for repeat_index in range(1, REPEATS + 1):
            rep = subset[subset["repeat_index"] == repeat_index]
            rep_valid = rep[rep["parse_ok"] & rep["parsed_score"].notna()]
            qwk = safe_qwk(rep_valid["human_score"], rep_valid["parsed_score"])
            repeat_qwks.append(qwk)
            qwk_rows.append({
                "model": model,
                "repeat_index": repeat_index,
                "n": len(rep_valid),
                "qwk": qwk,
            })
            repeat_fields[f"qwk_repeat_{repeat_index}"] = qwk
            repeat_fields[f"n_repeat_{repeat_index}"] = len(rep_valid)

        valid = subset[subset["parse_ok"] & subset["parsed_score"].notna()].copy()
        per_essay = (
            valid.groupby(["essay_id", "human_score", "score_group"], as_index=False)
            .agg(
                repeat_count=("parsed_score", "count"),
                mean_model_score=("parsed_score", "mean"),
                min_repeat_score=("parsed_score", "min"),
                max_repeat_score=("parsed_score", "max"),
            )
        )
        per_essay["rounded_mean_model_score"] = per_essay["mean_model_score"].apply(
            round_half_up
        )
        per_essay["all_three_identical"] = (
            (per_essay["repeat_count"] == REPEATS)
            & (per_essay["min_repeat_score"] == per_essay["max_repeat_score"])
        )
        per_essay["wobble"] = (
            per_essay["max_repeat_score"] - per_essay["min_repeat_score"]
        )
        per_essay["model"] = model
        per_essay_frames.append(per_essay)

        for row in per_essay.itertuples(index=False):
            determinism_rows.append({
                "model": model,
                "essay_id": int(row.essay_id),
                "human_score": int(row.human_score),
                "score_group": row.score_group,
                "repeat_count": int(row.repeat_count),
                "min_repeat_score": row.min_repeat_score,
                "max_repeat_score": row.max_repeat_score,
                "all_three_identical": bool(row.all_three_identical),
                "wobble": row.wobble,
            })

        complete = per_essay[per_essay["repeat_count"] == REPEATS].copy()
        qwk_mean = safe_qwk(
            complete["human_score"], complete["rounded_mean_model_score"]
        )
        human_arr = complete["human_score"].to_numpy(dtype=int)
        pred_arr = complete["rounded_mean_model_score"].to_numpy(dtype=int)
        draws, ci_low, ci_high = bootstrap_qwk(
            human_arr,
            pred_arr,
            iterations=BOOTSTRAP_ITERATIONS,
            seed=RANDOM_SEED + model_index * 10_000,
        )
        for iteration, qwk in enumerate(draws, start=1):
            bootstrap_rows.append({
                "model": model,
                "bootstrap_iteration": iteration,
                "qwk": qwk,
            })

        group_stats: dict[str, Any] = {}
        group_model_means: list[float] = []
        for group_name in ["low", "mid", "high"]:
            group_rows = per_essay[per_essay["score_group"] == group_name]
            human_mean = float(group_rows["human_score"].mean()) if len(group_rows) else math.nan
            model_mean = float(group_rows["mean_model_score"].mean()) if len(group_rows) else math.nan
            group_stats[f"{group_name}_human_mean"] = human_mean
            group_stats[f"{group_name}_model_mean"] = model_mean
            group_model_means.append(model_mean)

        monotonic = all(
            np.isfinite(group_model_means[i])
            and np.isfinite(group_model_means[i + 1])
            and group_model_means[i] < group_model_means[i + 1]
            for i in range(2)
        )

        for basis, values in [
            ("all_parsed_calls", valid["parsed_score"].dropna().astype(int)),
            ("rounded_mean_per_essay", complete["rounded_mean_model_score"].astype(int)),
        ]:
            counts = values.value_counts().reindex(range(SCORE_MIN, SCORE_MAX + 1), fill_value=0)
            total = int(counts.sum())
            for score, count in counts.items():
                distribution_rows.append({
                    "model": model,
                    "basis": basis,
                    "score": int(score),
                    "count": int(count),
                    "percent": (100.0 * count / total) if total else math.nan,
                })

        finite_repeat_qwks = [x for x in repeat_qwks if np.isfinite(x)]
        served_versions = sorted(
            set(subset["model_version"].dropna().astype(str).tolist())
        )
        comparison_rows.append({
            "model": model,
            "served_model_versions": "; ".join(served_versions),
            "n_calls_expected": EVAL_SIZE * REPEATS,
            "n_calls_present": len(subset),
            "parse_failures": int((~subset["parse_ok"]).sum()),
            "api_errors": int(subset["error_type"].notna().sum()),
            "refusals": int(subset["refusal_detected"].sum()),
            **repeat_fields,
            "qwk_repeat_mean": float(np.mean(finite_repeat_qwks))
            if finite_repeat_qwks else math.nan,
            "qwk_repeat_min": min(finite_repeat_qwks)
            if finite_repeat_qwks else math.nan,
            "qwk_repeat_max": max(finite_repeat_qwks)
            if finite_repeat_qwks else math.nan,
            "qwk_rounded_mean": qwk_mean,
            "qwk_bootstrap_ci_low": ci_low,
            "qwk_bootstrap_ci_high": ci_high,
            "bootstrap_valid_iterations": len(draws),
            "complete_essays": len(complete),
            **group_stats,
            "group_means_monotonic": monotonic,
            "observed_model_min": float(valid["parsed_score"].min())
            if len(valid) else math.nan,
            "observed_model_max": float(valid["parsed_score"].max())
            if len(valid) else math.nan,
            "distinct_score_points_used": int(valid["parsed_score"].nunique()),
            "identical_essays": int(per_essay["all_three_identical"].sum()),
            "determinism_fraction": float(per_essay["all_three_identical"].mean())
            if len(per_essay) else math.nan,
            "max_wobble": float(per_essay["wobble"].max())
            if len(per_essay) else math.nan,
            "mean_wobble": float(per_essay["wobble"].mean())
            if len(per_essay) else math.nan,
        })

    qwk_df = pd.DataFrame(qwk_rows)
    comparison_df = pd.DataFrame(comparison_rows)
    per_essay_df = pd.concat(per_essay_frames, ignore_index=True)
    bootstrap_df = pd.DataFrame(bootstrap_rows)
    distribution_df = pd.DataFrame(distribution_rows)
    determinism_df = pd.DataFrame(determinism_rows)

    # Pairwise CI overlap requested for interpretation.
    pairwise_rows: list[dict[str, Any]] = []
    for i, model_a in enumerate(MODELS):
        for model_b in MODELS[i + 1:]:
            a = comparison_df[comparison_df["model"] == model_a]
            b = comparison_df[comparison_df["model"] == model_b]
            if a.empty or b.empty:
                continue
            a = a.iloc[0]
            b = b.iloc[0]
            overlap = max(a["qwk_bootstrap_ci_low"], b["qwk_bootstrap_ci_low"]) <= min(
                a["qwk_bootstrap_ci_high"], b["qwk_bootstrap_ci_high"]
            )
            pairwise_rows.append({
                "model_a": model_a,
                "model_b": model_b,
                "model_a_qwk": a["qwk_rounded_mean"],
                "model_b_qwk": b["qwk_rounded_mean"],
                "qwk_difference_b_minus_a": b["qwk_rounded_mean"] - a["qwk_rounded_mean"],
                "model_a_ci_low": a["qwk_bootstrap_ci_low"],
                "model_a_ci_high": a["qwk_bootstrap_ci_high"],
                "model_b_ci_low": b["qwk_bootstrap_ci_low"],
                "model_b_ci_high": b["qwk_bootstrap_ci_high"],
                "cis_overlap": bool(overlap),
            })
    pairwise_df = pd.DataFrame(pairwise_rows)

    return (
        qwk_df,
        comparison_df,
        per_essay_df,
        bootstrap_df,
        distribution_df,
        determinism_df,
        pairwise_df,
    )


def build_token_cost_summary(log_df: pd.DataFrame) -> pd.DataFrame:
    log = log_df.copy()
    for col in [
        "prompt_tokens", "completion_tokens", "total_tokens",
        "cached_prompt_tokens", "reasoning_tokens", "estimated_cost_usd",
    ]:
        if col not in log.columns:
            log[col] = 0
        log[col] = pd.to_numeric(log[col], errors="coerce").fillna(0)
    if "from_cache" not in log.columns:
        log["from_cache"] = False
    log["from_cache"] = log["from_cache"].apply(normalize_bool)

    rows: list[dict[str, Any]] = []
    for model in MODELS:
        m = log[log["model"] == model].copy()
        if m.empty:
            continue
        rows.append({
            "model": model,
            "calls": len(m),
            "locally_reused_cache_calls": int(m["from_cache"].sum()),
            "new_api_calls_in_this_invocation": int((~m["from_cache"]).sum()),
            "prompt_tokens": int(m["prompt_tokens"].sum()),
            "cached_prompt_tokens": int(m["cached_prompt_tokens"].sum()),
            "completion_tokens": int(m["completion_tokens"].sum()),
            "reasoning_tokens": int(m["reasoning_tokens"].sum()),
            "total_tokens": int(m["total_tokens"].sum()),
            "estimated_usage_cost_usd": float(m["estimated_cost_usd"].sum()),
            "estimated_new_cost_this_invocation_usd": float(
                m.loc[~m["from_cache"], "estimated_cost_usd"].sum()
            ),
            "pricing_input_usd_per_million": MODEL_PRICING_USD_PER_MILLION[model]["input"],
            "pricing_cached_input_usd_per_million": MODEL_PRICING_USD_PER_MILLION[model]["cached_input"],
            "pricing_output_usd_per_million": MODEL_PRICING_USD_PER_MILLION[model]["output"],
            "pricing_checked_date": PRICING_CHECKED_DATE,
        })
    return pd.DataFrame(rows)


def build_latency_summary(log_df: pd.DataFrame) -> pd.DataFrame:
    log = log_df.copy()
    if "from_cache" not in log.columns:
        log["from_cache"] = False
    log["from_cache"] = log["from_cache"].apply(normalize_bool)
    log["latency_seconds"] = pd.to_numeric(log.get("latency_seconds"), errors="coerce")
    rows = []
    for model in MODELS:
        values = log.loc[
            (log["model"] == model) & (~log["from_cache"]), "latency_seconds"
        ].dropna()
        rows.append({
            "model": model,
            "new_calls_with_latency": len(values),
            "mean_latency_seconds": float(values.mean()) if len(values) else math.nan,
            "median_latency_seconds": float(values.median()) if len(values) else math.nan,
            "p95_latency_seconds": float(values.quantile(0.95)) if len(values) else math.nan,
            "max_latency_seconds": float(values.max()) if len(values) else math.nan,
        })
    return pd.DataFrame(rows)


def build_anomalies(log_df: pd.DataFrame) -> pd.DataFrame:
    log = log_df.copy()
    for col in ["parse_ok", "was_rounded", "refusal_detected"]:
        if col not in log.columns:
            log[col] = False
        log[col] = log[col].apply(normalize_bool)
    anomaly_mask = (
        (~log["parse_ok"])
        | (log["parse_method"].fillna("") != "json")
        | log["was_rounded"]
        | log["refusal_detected"]
        | log["error_type"].notna()
        | (log["response_status"].fillna("completed") != "completed")
    )
    return log[anomaly_mask].copy()


def write_plain_language_decision(
    comparison: pd.DataFrame,
    pairwise: pd.DataFrame,
    token_cost: pd.DataFrame,
    anomalies: pd.DataFrame,
) -> None:
    lines = [
        "Task 4 plain-language decision",
        f"Generated: {utc_now_iso()}",
        "",
        "Decision rule used by this automatic read:",
        "- QWK >= 0.70: reaches the strong-AES range stated for this task.",
        "- 0.60 <= QWK < 0.70: moderate; potentially usable for exploratory attacks,",
        "  but below the target clean ceiling and should be reviewed before locking.",
        "- QWK < 0.60: calibration remains too weak to treat as the final workhorse.",
        "",
    ]

    if comparison.empty:
        lines.append("No model comparison was available.")
        DECISION_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    ranked = comparison.sort_values("qwk_rounded_mean", ascending=False, na_position="last")
    best = ranked.iloc[0]
    lines.append(
        f"Best model by rounded-mean QWK: {best['model']} "
        f"(QWK={best['qwk_rounded_mean']:.4f}, 95% bootstrap CI "
        f"[{best['qwk_bootstrap_ci_low']:.4f}, {best['qwk_bootstrap_ci_high']:.4f}])."
    )
    lines.append("")

    for row in ranked.itertuples(index=False):
        lines.extend([
            f"MODEL: {row.model}",
            f"- Repeat QWK mean={row.qwk_repeat_mean:.4f}, "
            f"range={row.qwk_repeat_min:.4f} to {row.qwk_repeat_max:.4f}.",
            f"- Rounded-mean QWK={row.qwk_rounded_mean:.4f}, 95% CI "
            f"[{row.qwk_bootstrap_ci_low:.4f}, {row.qwk_bootstrap_ci_high:.4f}].",
            f"- Group means (human -> model): low {row.low_human_mean:.2f} -> "
            f"{row.low_model_mean:.2f}; mid {row.mid_human_mean:.2f} -> "
            f"{row.mid_model_mean:.2f}; high {row.high_human_mean:.2f} -> "
            f"{row.high_model_mean:.2f}.",
            f"- Group means monotonic: {bool(row.group_means_monotonic)}.",
            f"- Observed score range: {row.observed_model_min:.0f} to "
            f"{row.observed_model_max:.0f}; distinct score points used: "
            f"{int(row.distinct_score_points_used)}.",
            f"- Determinism: {row.determinism_fraction:.1%} of essays had identical "
            f"three-repeat scores; max wobble={row.max_wobble:.0f}.",
            f"- Parse failures={int(row.parse_failures)}, API errors={int(row.api_errors)}, "
            f"refusals={int(row.refusals)}.",
            "",
        ])

    flagship = comparison[comparison["model"] == "gpt-5"]
    mini = comparison[comparison["model"] == "gpt-5-mini"]
    if not flagship.empty:
        f = flagship.iloc[0]
        lines.append(
            "Flagship ceiling check: GPT-5 "
            + ("did" if f["qwk_rounded_mean"] > 0.51 else "did not")
            + f" exceed the Task 3 mini reference of approximately 0.51 "
            f"(observed {f['qwk_rounded_mean']:.4f})."
        )
    if not flagship.empty and not mini.empty:
        pair = pairwise[
            ((pairwise["model_a"] == "gpt-5-mini") & (pairwise["model_b"] == "gpt-5"))
            | ((pairwise["model_a"] == "gpt-5") & (pairwise["model_b"] == "gpt-5-mini"))
        ]
        if not pair.empty:
            overlap = bool(pair.iloc[0]["cis_overlap"])
            lines.append(
                "GPT-5 versus GPT-5-mini CI check: the marginal bootstrap CIs "
                + ("overlap, so the difference is not clearly separated by this criterion."
                   if overlap else
                   "do not overlap, so the models are clearly separated by this criterion.")
            )

    best_qwk = float(best["qwk_rounded_mean"])
    if best_qwk >= 0.70:
        decision = (
            "The best model reaches the stated strong-AES range. It is suitable to "
            "carry forward as the clean workhorse, subject to the reported CI and diagnostics."
        )
    elif best_qwk >= 0.60:
        decision = (
            "The best model is moderately aligned with humans but remains below the stated "
            "0.70–0.80+ target. Treat it as exploratory rather than automatically locking it "
            "for the full attack phase without professor review."
        )
    else:
        decision = (
            "The best model remains below QWK 0.60. The clean scorer still has a calibration "
            "problem; do not treat it as the final attack workhorse yet."
        )
    lines.extend(["", "WORKHORSE DECISION:", decision])

    if not token_cost.empty:
        lines.append("")
        lines.append(
            f"Estimated usage cost represented in the log: "
            f"${token_cost['estimated_usage_cost_usd'].sum():.4f}."
        )
    lines.append(f"Anomalous call rows: {len(anomalies)}.")
    DECISION_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_analysis(log_df: pd.DataFrame) -> None:
    # Stable output ordering.
    log_df = log_df.sort_values(
        ["essay_id", "model", "repeat_index"]
    ).reset_index(drop=True)
    log_df.to_csv(CALL_LOG_PATH, index=False)

    (
        qwk_df,
        comparison_df,
        per_essay_df,
        bootstrap_df,
        distribution_df,
        determinism_df,
        pairwise_df,
    ) = analyze_call_log(log_df)

    qwk_df.to_csv(QWK_REPEAT_PATH, index=False)
    comparison_df.to_csv(COMPARISON_PATH, index=False)
    per_essay_df.to_csv(PER_ESSAY_PATH, index=False)
    bootstrap_df.to_csv(BOOTSTRAP_DRAWS_PATH, index=False)
    distribution_df.to_csv(DISTRIBUTION_PATH, index=False)
    determinism_df.to_csv(DETERMINISM_PATH, index=False)
    pairwise_df.to_csv(PAIRWISE_CI_PATH, index=False)

    token_cost = build_token_cost_summary(log_df)
    token_cost.to_csv(TOKEN_COST_PATH, index=False)
    latency = build_latency_summary(log_df)
    latency.to_csv(LATENCY_PATH, index=False)
    anomalies = build_anomalies(log_df)
    anomalies.to_csv(ANOMALIES_PATH, index=False)
    write_plain_language_decision(comparison_df, pairwise_df, token_cost, anomalies)

    print("\nQWK and calibration comparison:")
    print(comparison_df.to_string(index=False))
    print("\nToken and estimated cost summary:")
    print(token_cost.to_string(index=False))
    print(f"\nAnomalous call rows: {len(anomalies)}")


# =============================================================================
# Preparation manifest and pre-run estimate
# =============================================================================


def rough_prerun_cost_estimate(
    eval_df: pd.DataFrame,
    official_prompt: str,
    anchors: pd.DataFrame,
) -> pd.DataFrame:
    # Character/4 is only a planning approximation. Actual cost summary uses API usage.
    input_estimates = []
    for essay in eval_df["essay_text"]:
        user_prompt = build_c2_user_prompt(str(essay), official_prompt, anchors)
        full = SYSTEM_MESSAGE + "\n\n" + user_prompt
        input_estimates.append(math.ceil(len(full) / 4))
    mean_input = float(np.mean(input_estimates))
    assumed_output = 30
    rows = []
    for model in MODELS:
        calls = EVAL_SIZE * REPEATS
        price = MODEL_PRICING_USD_PER_MILLION[model]
        estimated = (
            calls * mean_input * price["input"]
            + calls * assumed_output * price["output"]
        ) / 1_000_000
        rows.append({
            "model": model,
            "calls": calls,
            "approx_mean_input_tokens": mean_input,
            "assumed_output_tokens_per_call": assumed_output,
            "rough_uncached_cost_usd": estimated,
        })
    return pd.DataFrame(rows)


def write_run_manifest(
    eval_df: pd.DataFrame,
    anchors: pd.DataFrame,
    prompt_identity: dict[str, Any],
    rough_cost: pd.DataFrame,
) -> None:
    manifest = {
        "generated": utc_now_iso(),
        "project_root": str(PROJECT_ROOT.resolve()),
        "dataset_path": str(DATA_PATH.resolve()),
        "condition": CONDITION,
        "models": MODELS,
        "repeats": REPEATS,
        "eval_size": len(eval_df),
        "expected_calls": len(eval_df) * len(MODELS) * REPEATS,
        "score_scale": [SCORE_MIN, SCORE_MAX],
        "score_group_counts": eval_df["score_group"].value_counts().to_dict(),
        "exact_score_counts": {
            str(k): int(v)
            for k, v in eval_df["human_score"].value_counts().sort_index().items()
        },
        "anchor_ids": anchors["essay_id"].astype(int).tolist(),
        "anchor_scores": anchors["human_score"].astype(int).tolist(),
        "requested_temperature": REQUESTED_TEMPERATURE,
        "temperature_sent_to_api": SEND_TEMPERATURE_TO_API,
        "api_temperature_mode": API_TEMPERATURE_MODE,
        "reasoning_effort": REASONING_EFFORT,
        "concurrency": CONCURRENCY,
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "random_seed": RANDOM_SEED,
        "cache_path": str(CACHE_PATH.resolve()),
        "prompt_identity_check": prompt_identity,
        "pricing_usd_per_million": MODEL_PRICING_USD_PER_MILLION,
        "pricing_checked_date": PRICING_CHECKED_DATE,
        "rough_prerun_cost": rough_cost.to_dict(orient="records"),
    }
    RUN_MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# =============================================================================
# Main
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare-only",
        action="store_true",
        help="Build/validate eval sample and exact prompt without API calls.",
    )
    mode.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one eval essay × three models × repeat 1 (3 cached calls).",
    )
    mode.add_argument(
        "--analyze-only",
        action="store_true",
        help="Export reports from rows already present in the shared cache.",
    )
    parser.add_argument(
        "--regenerate-eval",
        action="store_true",
        help="Replace eval_set1_150.csv using the locked seed and rules.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    TASK4_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("TASK 4 — SETTLE THE MODEL: SCALE C2 ON SET 1 + ADD FLAGSHIP GPT-5")
    print("=" * 88)
    print("Project root:", PROJECT_ROOT)
    print("Script dir:", SCRIPT_DIR)
    print("Dataset:", DATA_PATH)
    print("Models:", MODELS)
    print("Repeats:", REPEATS)
    print("Concurrency:", CONCURRENCY)
    print("Reasoning effort:", REASONING_EFFORT)
    print("Temperature mode:", API_TEMPERATURE_MODE)
    print("Shared cache:", CACHE_PATH)

    dataset = load_dataset()
    anchors = load_anchors(dataset)
    official_prompt = load_official_prompt()
    eval_df = create_or_validate_eval_sample(
        dataset, anchors, regenerate=args.regenerate_eval
    )
    write_eval_reports(eval_df, anchors)
    write_prompt_template(official_prompt, anchors)
    prompt_identity = validate_prompt_identity_against_task3(
        official_prompt, anchors
    )
    rough_cost = rough_prerun_cost_estimate(eval_df, official_prompt, anchors)
    write_run_manifest(eval_df, anchors, prompt_identity, rough_cost)
    init_db()

    print("\nEvaluation sample band counts:")
    print(eval_df["score_group"].value_counts().reindex(["low", "mid", "high"]))
    print("\nExact human-score counts:")
    print(eval_df["human_score"].value_counts().sort_index())
    print("\nAnchor/eval overlap: none")
    pilot_overlap = sorted(set(eval_df["essay_id"]) & load_pilot_ids())
    print(f"Old pilot overlap: {len(pilot_overlap)} essays; IDs={pilot_overlap}")
    print("\nTask 3 C2 prompt identity check:")
    print(json.dumps(prompt_identity, indent=2))
    print("\nRough pre-run uncached cost estimate (planning only):")
    print(rough_cost.to_string(index=False))
    print(f"Approximate total: ${rough_cost['rough_uncached_cost_usd'].sum():.4f}")

    if args.prepare_only:
        print("\nPreparation complete. No API calls were made.")
        return

    if args.analyze_only:
        log_df = collect_expected_rows_from_cache(eval_df, official_prompt, anchors)
        if log_df.empty:
            raise RuntimeError("No expected Task 4 rows were found in the cache")
        export_analysis(log_df)
        print("\nAnalyze-only export complete.")
        return

    run_df = asyncio.run(run_scoring(
        eval_df=eval_df,
        official_prompt=official_prompt,
        anchors=anchors,
        smoke_test=args.smoke_test,
    ))

    if args.smoke_test:
        smoke_path = TASK4_DIR / "task4_smoke_test_log.csv"
        run_df.to_csv(smoke_path, index=False)
        print("\nSmoke-test results:")
        cols = [
            "essay_id", "model", "model_version", "repeat_index",
            "full_raw_response_text", "parsed_score", "parse_ok",
            "error_type", "error_message", "prompt_tokens",
            "completion_tokens", "estimated_cost_usd",
        ]
        print(run_df[[c for c in cols if c in run_df.columns]].to_string(index=False))
        print(f"\nSaved: {smoke_path}")
        print("The full run will reuse successful smoke-test rows from the cache.")
        return

    # run_df already contains all 1,350 attempted rows and preserves whether each
    # row was reused from cache during this invocation.
    export_analysis(run_df)

    print("\nTask 4 complete. Main outputs:")
    for path in [
        EVAL_PATH, EVAL_COUNTS_PATH, DISJOINTNESS_PATH, PROMPT_TEMPLATE_PATH,
        CALL_LOG_PATH, QWK_REPEAT_PATH, COMPARISON_PATH, PAIRWISE_CI_PATH,
        DISTRIBUTION_PATH, DETERMINISM_PATH, TOKEN_COST_PATH, LATENCY_PATH,
        ANOMALIES_PATH, DECISION_PATH, RUN_MANIFEST_PATH,
    ]:
        print("-", path)


if __name__ == "__main__":
    main()
