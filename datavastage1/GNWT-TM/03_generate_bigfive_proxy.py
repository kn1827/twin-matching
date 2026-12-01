#!/usr/bin/env python3
"""Generate an auditable LLM-inferred Big Five proxy from personas.csv.

Important: these are NOT participant-completed BFI-10 scores. They are weak,
model-inferred proxies from limited survey evidence. Use a model family
independent of the GNWT twin model.

The script uses an OpenAI-compatible Chat Completions endpoint. Configure:
  LLM_API_KEY   required for live mode
  LLM_MODEL     required for live mode; choose a family different from the twin
  LLM_BASE_URL  optional; defaults to https://api.openai.com/v1

Examples:
  # Build request preview without calling an LLM
  python 03_generate_bigfive_proxy.py --input artifacts/02_personas/personas.csv \
      --out-dir artifacts/03_bigfive --limit 10 --dry-run

  # Pilot 10 participants, 3 runs each
  python 03_generate_bigfive_proxy.py --input artifacts/02_personas/personas.csv \
      --out-dir artifacts/03_bigfive --limit 10 --runs 3

  # Full run; resumable after interruption
  python 03_generate_bigfive_proxy.py --input artifacts/02_personas/personas.csv \
      --out-dir artifacts/03_bigfive --runs 3 --resume

Output files:
  bigfive_run_details.jsonl  one record per person/run, includes raw model text
  bigfive_run_scores.csv     one row per person/run
  bigfive_proxy.csv          aggregated OCEAN scores and dispersion
  bigfive_generation_report.json
  bigfive_requests_preview.jsonl (dry-run only)
"""
from __future__ import annotations
import argparse
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

PROMPT_VERSION = "bigfive-proxy-v1.0"
TRAITS = ["O", "C", "E", "A", "N"]
TRAIT_NAMES = {
    "O": "Openness to Experience",
    "C": "Conscientiousness",
    "E": "Extraversion",
    "A": "Agreeableness",
    "N": "Neuroticism",
}

SYSTEM_PROMPT = """You are a cautious research measurement assistant. You are NOT the participant and you do NOT have access to the participant's actual answers to a personality inventory.

Your task is to produce an explicitly weak, evidence-limited estimate of five broad Big Five trait proxies from the supplied pre-event survey evidence. These estimates are exploratory model inferences, NOT validated BFI-10 scores, diagnoses, or facts about the person.

Rules:
1. Use only the supplied interest ratings and the two explicitly defined preference distributions. Do not use demographics, names, gender, race, field, career, or unmapped numeric survey codes. Those fields are intentionally not supplied.
2. Do not treat self-ratings of attractiveness, sincerity, intelligence, fun, or ambition as Big Five measurements. They are intentionally not supplied.
3. Interests and partner preferences are weak and indirect evidence. Do not make strong personality claims from them. When evidence is insufficient for a trait, set its score to null and confidence to a low value rather than inventing precision.
4. Scores, when provided, must be between 0.0 and 1.0. Interpret 0.5 as the midpoint of this proxy scale, NOT as a population norm or an actual questionnaire midpoint.
5. Confidence must also be between 0.0 and 1.0 and should usually be low because the evidence is indirect. Do not equate confidence with statistical probability.
6. Evidence must quote or summarize only observable input facts. Do not give hidden reasoning or unsupported causal explanations.
7. Return exactly one valid JSON object, with keys O, C, E, A, N, overall_evidence_quality, limitations. No Markdown fences and no text outside JSON."""

USER_PROMPT_TEMPLATE = """Estimate a cautious Big Five proxy from this limited pre-event survey evidence.

Participant record (pseudonymous ID only):
{profile_json}

For each trait O, C, E, A, N return:
- score: number in [0,1] or null if evidence is insufficient;
- confidence: number in [0,1], usually low;
- evidence: up to 3 short strings describing the observed survey evidence only.

Also return overall_evidence_quality as one of: very_low, low, moderate; and a short limitations string.

Remember: this is not a real BFI-10 response. Do not claim to know the participant's actual personality."""


def safe_json_load(value: Any) -> dict:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("profile_for_llm_json is empty")
    obj = json.loads(value)
    if not isinstance(obj, dict):
        raise ValueError("profile_for_llm_json must contain a JSON object")
    return obj


def select_evidence_profile(profile: dict) -> dict:
    """Whitelist only indirect, non-demographic survey observations."""
    allowed = [
        "interest_ratings_1_to_10",
        "top_five_interests_by_rating",
        "partner_choice_priority_distribution_pref1",
        "perceived_other_gender_priority_distribution_pref2",
    ]
    selected = {k: profile.get(k) for k in allowed if k in profile}
    if not selected:
        raise ValueError("No allowed evidence fields found in persona profile")
    selected["measurement_warning"] = (
        "These are indirect interests/preferences, not validated personality items. "
        "The source dataset contains no participant-completed Big Five inventory."
    )
    return selected


def parse_json_from_text(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Model response did not contain a JSON object")
        obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("Model JSON response must be an object")
    return obj


def validate_result(obj: dict) -> dict:
    clean = {}
    for trait in TRAITS:
        if trait not in obj or not isinstance(obj[trait], dict):
            raise ValueError(f"Missing trait object: {trait}")
        item = obj[trait]
        score = item.get("score")
        confidence = item.get("confidence")
        evidence = item.get("evidence", [])
        if score is not None:
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= float(score) <= 1:
                raise ValueError(f"{trait}.score must be null or a number in [0,1]")
            score = float(score)
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= float(confidence) <= 1:
            raise ValueError(f"{trait}.confidence must be a number in [0,1]")
        if not isinstance(evidence, list) or not all(isinstance(x, str) for x in evidence):
            raise ValueError(f"{trait}.evidence must be a list of strings")
        clean[trait] = {
            "score": score,
            "confidence": float(confidence),
            "evidence": evidence[:3],
        }
    quality = obj.get("overall_evidence_quality", "very_low")
    if quality not in {"very_low", "low", "moderate"}:
        quality = "very_low"
    limitations = obj.get("limitations", "")
    if not isinstance(limitations, str):
        limitations = str(limitations)
    clean["overall_evidence_quality"] = quality
    clean["limitations"] = limitations[:1000]
    return clean


def call_llm(profile: dict, model: str, base_url: str, api_key: str,
             temperature: float, timeout: int, max_retries: int) -> tuple[dict, str]:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    user_prompt = USER_PROMPT_TEMPLATE.format(
        profile_json=json.dumps(profile, ensure_ascii=False, indent=2)
    )
    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {response.status_code}: {response.text[:500]}")
            response.raise_for_status()
            body = response.json()
            content = body["choices"][0]["message"]["content"]
            parsed = validate_result(parse_json_from_text(content))
            return parsed, content
        except Exception as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            time.sleep(min(30, (2 ** attempt) + random.random()))
    raise RuntimeError(f"LLM call failed after retries: {last_error}")


def load_done(path: Path) -> set[tuple[int, int]]:
    done = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                if item.get("status") == "ok":
                    done.add((int(item["iid"]), int(item["run"])))
            except Exception:
                continue
    return done


def main():
    ap = argparse.ArgumentParser(description="Generate an auditable Big Five proxy using an independent LLM")
    ap.add_argument("--input", required=True, help="Path to artifacts/02_personas/personas.csv")
    ap.add_argument("--prompt-config", default=None, help="Optional bigfive_prompt_v1.json for version tracking")
    ap.add_argument("--out-dir", default="artifacts/03_bigfive")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None, help="For pilot runs, e.g. 10")
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--pause", type=float, default=0.5)
    ap.add_argument("--dry-run", action="store_true", help="Create request preview without calling an LLM")
    ap.add_argument("--resume", action="store_true", help="Skip iid/run pairs already saved successfully")
    args = ap.parse_args()

    if args.runs < 1:
        raise SystemExit("--runs must be >= 1")
    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    personas = pd.read_csv(input_path)
    required = {"iid", "profile_for_llm_json"}
    if not required.issubset(personas.columns):
        raise SystemExit(f"Input CSV missing columns: {sorted(required - set(personas.columns))}")
    if personas["iid"].isna().any() or personas["iid"].duplicated().any():
        raise SystemExit("iid must be present and unique in personas.csv")
    if args.limit is not None:
        personas = personas.head(args.limit).copy()

    details_path = out_dir / "bigfive_run_details.jsonl"
    prompt_config = None
    if args.prompt_config:
        prompt_config = json.loads(Path(args.prompt_config).read_text(encoding="utf-8"))
        if prompt_config.get("prompt_version") != PROMPT_VERSION:
            raise SystemExit("Prompt config version does not match this script. Keep the script and prompt config synchronized.")
    preview_path = out_dir / "bigfive_requests_preview.jsonl"
    done = load_done(details_path) if args.resume else set()

    api_key = os.getenv("LLM_API_KEY")
    model = os.getenv("LLM_MODEL")
    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    if not args.dry_run and (not api_key or not model):
        raise SystemExit("Set LLM_API_KEY and LLM_MODEL environment variables before live mode.")

    requests_preview = []
    n_calls = 0
    n_skipped = 0
    with details_path.open("a", encoding="utf-8") as details_f:
        for _, row in personas.iterrows():
            iid = int(row["iid"])
            raw_profile = safe_json_load(row["profile_for_llm_json"])
            evidence_profile = select_evidence_profile(raw_profile)
            for run in range(1, args.runs + 1):
                if (iid, run) in done:
                    n_skipped += 1
                    continue
                request_record = {
                    "iid": iid,
                    "run": run,
                    "prompt_version": PROMPT_VERSION,
                    "profile_sent_to_model": evidence_profile,
                }
                if args.dry_run:
                    requests_preview.append(request_record)
                    continue
                started = datetime.now(timezone.utc).isoformat()
                try:
                    result, raw_text = call_llm(
                        evidence_profile, model, base_url, api_key,
                        args.temperature, args.timeout, args.max_retries
                    )
                    record = {
                        "iid": iid,
                        "run": run,
                        "status": "ok",
                        "timestamp_utc": started,
                        "model": model,
                        "base_url": base_url,
                        "temperature": args.temperature,
                        "prompt_version": PROMPT_VERSION,
                        "result": result,
                        "raw_response": raw_text,
                    }
                    details_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    details_f.flush()
                    n_calls += 1
                    time.sleep(max(0, args.pause))
                except Exception as exc:
                    record = {
                        "iid": iid, "run": run, "status": "error",
                        "timestamp_utc": started, "model": model,
                        "prompt_version": PROMPT_VERSION, "error": str(exc),
                    }
                    details_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    details_f.flush()
                    print(f"WARNING iid={iid}, run={run}: {exc}")

    if args.dry_run:
        with preview_path.open("w", encoding="utf-8") as f:
            for item in requests_preview:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        report = {
            "mode": "dry_run_no_api_calls",
            "input_people": int(len(personas)),
            "runs_per_person": int(args.runs),
            "planned_api_calls": int(len(requests_preview)),
            "preview_file": str(preview_path),
            "prompt_version": PROMPT_VERSION,
            "note": "No Big Five values were generated in dry-run mode."
        }
        (out_dir / "bigfive_generation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    # Read JSONL and build one row per successful iid/run.
    successful_by_key = {}
    errors = 0
    with details_path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                key = (int(rec["iid"]), int(rec["run"]))
                if rec.get("status") == "ok":
                    successful_by_key[key] = rec  # latest successful record wins
                elif rec.get("status") == "error":
                    errors += 1
            except Exception:
                continue
    # Restrict aggregation to current input IDs and deduplicate iid/run records.
    current_ids = set(personas["iid"].astype(int))
    successful = [r for (iid, _), r in successful_by_key.items() if iid in current_ids]
    successful.sort(key=lambda r: (int(r["iid"]), int(r["run"])))

    long_rows = []
    for rec in successful:
        row = {"iid": int(rec["iid"]), "run": int(rec["run"]), "model": rec.get("model"),
               "prompt_version": rec.get("prompt_version"), "timestamp_utc": rec.get("timestamp_utc")}
        result = rec["result"]
        for trait in TRAITS:
            row[f"{trait}_score"] = result[trait]["score"]
            row[f"{trait}_confidence"] = result[trait]["confidence"]
            row[f"{trait}_evidence_json"] = json.dumps(result[trait]["evidence"], ensure_ascii=False)
        row["overall_evidence_quality"] = result.get("overall_evidence_quality")
        row["limitations"] = result.get("limitations")
        long_rows.append(row)
    long_df = pd.DataFrame(long_rows)
    if not long_df.empty:
        long_df.to_csv(out_dir / "bigfive_run_scores.csv", index=False, encoding="utf-8-sig")

    aggregate_rows = []
    for iid in personas["iid"].astype(int):
        subset = long_df[long_df["iid"] == iid] if not long_df.empty else pd.DataFrame()
        agg = {"iid": int(iid), "n_successful_runs": int(len(subset))}
        for trait in TRAITS:
            vals = pd.to_numeric(subset[f"{trait}_score"], errors="coerce").dropna() if not subset.empty else pd.Series(dtype=float)
            conf = pd.to_numeric(subset[f"{trait}_confidence"], errors="coerce").dropna() if not subset.empty else pd.Series(dtype=float)
            agg[trait] = float(vals.mean()) if len(vals) >= 2 else np.nan
            agg[f"{trait}_sd"] = float(vals.std(ddof=1)) if len(vals) >= 2 else np.nan
            agg[f"{trait}_n_valid"] = int(len(vals))
            agg[f"{trait}_confidence_mean"] = float(conf.mean()) if len(conf) else np.nan
        agg["proxy_status"] = "complete" if all(agg[f"{t}_n_valid"] == args.runs for t in TRAITS) else "partial_or_insufficient"
        aggregate_rows.append(agg)
    aggregate = pd.DataFrame(aggregate_rows)
    aggregate.to_csv(out_dir / "bigfive_proxy.csv", index=False, encoding="utf-8-sig")

    report = {
        "mode": "live_llm_calls",
        "input_file": str(input_path),
        "n_people_requested": int(len(personas)),
        "runs_per_person_requested": int(args.runs),
        "successful_person_run_calls_in_log": int(len(successful)),
        "error_records_in_log": int(errors),
        "expected_calls": int(len(personas) * args.runs),
        "current_execution_successful_calls": int(n_calls),
        "skipped_existing_calls": int(n_skipped),
        "model": model,
        "base_url": base_url,
        "temperature": args.temperature,
        "prompt_version": PROMPT_VERSION,
        "aggregation_rule": "mean of >=2 non-null valid run scores; sample SD; null otherwise",
        "important_warning": "LLM-inferred proxy, not participant-completed BFI-10 or validated personality measurement."
    }
    (out_dir / "bigfive_generation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Aggregated output: {out_dir / 'bigfive_proxy.csv'}")

if __name__ == "__main__":
    main()
