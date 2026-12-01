#!/usr/bin/env python3
"""Build deterministic, auditable profile personas from speed_dating_persons.csv.

This step does NOT call an LLM and does NOT infer Big Five scores.
It preserves source codes whose codebook semantics have not yet been verified.
Sensitive audit fields (gender/race codes) are retained for research auditing,
but are deliberately excluded from persona_text/profile_for_llm.

Usage:
  python 02_build_personas.py --input TWIN/speed_dating_persons.csv --out-dir artifacts/02_personas
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

INTERESTS = [
    "sports", "tvsports", "exercise", "dining", "museums", "art", "hiking",
    "gaming", "clubbing", "reading", "tv", "theater", "movies", "concerts",
    "music", "shopping", "yoga",
]

SELF_RATING_COLS = {
    "attr3_1": "attractiveness",
    "sinc3_1": "sincerity",
    "intel3_1": "intelligence",
    "fun3_1": "fun",
    "amb3_1": "ambition",
}

PREFERENCE_LABELS = {
    "attr": "attractiveness",
    "sinc": "sincerity",
    "intel": "intelligence",
    "fun": "fun",
    "amb": "ambition",
    "shar": "shared_interests",
}

PREF_GROUPS = {
    # Semantics taken from the user's preprocessing-code comments.
    "pref1": "importance_when_choosing_a_partner",
    "pref2": "perceived_importance_to_the_other_gender",
    # Keep pref4 neutral until its exact questionnaire wording is confirmed.
    "pref4": "pref4_uninterpreted_until_codebook_verified",
}

SURVEY_CODE_COLS = ["goal", "date", "go_out", "imprace", "imprelig", "exphappy"]


def as_number(value: Any):
    if pd.isna(value):
        return None
    x = float(value)
    if x.is_integer():
        return int(x)
    return x


def clean_text(value: Any):
    if pd.isna(value):
        return None
    value = " ".join(str(value).split())
    return value if value else None


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def build_distribution(row: pd.Series, prefix: str):
    """Return a six-dimension normalized preference distribution or None."""
    result = {}
    cols = []
    for short, label in PREFERENCE_LABELS.items():
        col = f"{prefix}_{short}"
        cols.append(col)
        value = row.get(col, np.nan)
        result[label] = as_number(value)
    vals = [result[k] for k in result]
    if any(v is None for v in vals):
        return None
    total = float(sum(vals))
    # Keep the six values in a stable schema. Validation/reporting separately
    # records whether the available source row sums to one.
    return result


def build_person_record(row: pd.Series):
    iid = int(row["iid"])
    wave = int(row["wave"])

    interest_ratings = {
        interest: as_number(row.get(interest, np.nan))
        for interest in INTERESTS
    }
    observed_interests = [(k, v) for k, v in interest_ratings.items() if v is not None]
    # Stable sorting means ties follow the fixed INTERESTS order above.
    top_interests = sorted(observed_interests, key=lambda kv: -kv[1])[:5]

    self_ratings = {
        label: as_number(row.get(col, np.nan))
        for col, label in SELF_RATING_COLS.items()
    }

    survey_codes = {
        col: as_number(row.get(col, np.nan))
        for col in SURVEY_CODE_COLS
    }

    pref1 = build_distribution(row, "pref1")
    pref2 = build_distribution(row, "pref2")
    pref4 = build_distribution(row, "pref4")

    age = as_number(row.get("age", np.nan))
    field = clean_text(row.get("field"))
    career = clean_text(row.get("career"))

    # These are deliberately isolated from the text sent to an LLM.
    audit_attributes = {
        "gender_code": as_number(row.get("gender", np.nan)),
        "race_code": as_number(row.get("race", np.nan)),
    }

    profile_for_llm = {
        "participant_id": iid,
        "age": age,
        "field_of_study_text": field,
        "career_text": career,
        # Preserve codes; do not assign meanings until the codebook is checked.
        "survey_response_codes": survey_codes,
        "interest_ratings_1_to_10": interest_ratings,
        "top_five_interests_by_rating": [
            {"interest": k, "rating": v} for k, v in top_interests
        ],
        "self_ratings_1_to_10": self_ratings,
        "partner_choice_priority_distribution_pref1": pref1,
        "perceived_other_gender_priority_distribution_pref2": pref2,
        # pref4 is preserved but not interpreted or narrated.
        "pref4_uninterpreted": pref4,
        "limitations": [
            "This is a profile summary, not a directly measured personality assessment.",
            "Do not infer protected traits or psychological diagnoses.",
            "Do not treat survey response codes as meaningful labels without the codebook.",
            "Big Five scores are not present in this file and must not be fabricated.",
        ],
    }

    # Deterministic, conservative English summary. Only explicit fields are described.
    parts = [f"Participant profile ID {iid}."]
    if age is not None:
        parts.append(f"Age reported in the survey: {age}.")
    if field:
        parts.append(f"Field of study (self-reported): {field}.")
    if career:
        parts.append(f"Career or occupation (self-reported): {career}.")
    if top_interests:
        interest_text = ", ".join(f"{name} ({score}/10)" for name, score in top_interests)
        parts.append(f"Highest-rated interests: {interest_text}.")
    if any(v is not None for v in self_ratings.values()):
        sr = ", ".join(
            f"{k}: {v}/10" for k, v in self_ratings.items() if v is not None
        )
        parts.append(f"Self-ratings recorded in the survey: {sr}.")
    if pref1:
        p1 = ", ".join(f"{k}: {v:.2f}" for k, v in pref1.items())
        parts.append(f"Partner-choice priorities (normalized survey distribution): {p1}.")
    if pref2:
        p2 = ", ".join(f"{k}: {v:.2f}" for k, v in pref2.items())
        parts.append(f"Perceived priorities of the other gender (normalized survey distribution): {p2}.")
    if any(v is not None for v in survey_codes.values()):
        code_text = ", ".join(f"{k}={v}" for k, v in survey_codes.items() if v is not None)
        parts.append(f"Other survey response codes, retained without semantic relabeling: {code_text}.")
    parts.append(
        "This summary contains only recorded survey information. It does not establish Big Five traits or other unmeasured psychological attributes."
    )
    persona_text = " ".join(parts)

    # Completeness counts only the fields considered for this profile builder.
    completeness_fields = (
        ["age", "field", "career"] + INTERESTS + list(SELF_RATING_COLS) + SURVEY_CODE_COLS
    )
    observed = sum(pd.notna(row.get(c, np.nan)) for c in completeness_fields)
    completeness = observed / len(completeness_fields)

    return {
        "iid": iid,
        "source_wave": wave,
        "age": age,
        "field": field,
        "career": career,
        "goal_code_unmapped": survey_codes["goal"],
        "interest_ratings_json": json_dumps(interest_ratings),
        "top_five_interests_json": json_dumps(
            [{"interest": k, "rating": v} for k, v in top_interests]
        ),
        "self_ratings_json": json_dumps(self_ratings),
        "pref1_json": json_dumps(pref1),
        "pref2_json": json_dumps(pref2),
        "pref4_json_uninterpreted": json_dumps(pref4),
        "survey_codes_json_unmapped": json_dumps(survey_codes),
        "audit_gender_code_excluded_from_persona_text": audit_attributes["gender_code"],
        "audit_race_code_excluded_from_persona_text": audit_attributes["race_code"],
        "profile_completeness": round(completeness, 4),
        "profile_for_llm_json": json_dumps(profile_for_llm),
        "persona_text": persona_text,
    }


def validate_source(persons: pd.DataFrame):
    required = {"iid", "wave", "gender", "race", "age", "field", "career"}
    missing = sorted(required - set(persons.columns))
    if missing:
        raise ValueError(f"Missing required columns in source CSV: {missing}")
    if persons["iid"].isna().any():
        raise ValueError("iid contains missing values")
    if persons["iid"].duplicated().any():
        dup = persons.loc[persons["iid"].duplicated(keep=False), "iid"].tolist()[:10]
        raise ValueError(f"iid is not unique; examples: {dup}")
    if persons["wave"].isna().any():
        raise ValueError("wave contains missing values")

    pref_checks = {}
    for group in ("pref1", "pref2", "pref4"):
        cols = [f"{group}_{s}" for s in PREFERENCE_LABELS]
        present = [c for c in cols if c in persons.columns]
        if len(present) != 6:
            pref_checks[group] = {"status": "missing_columns", "columns_found": present}
            continue
        sums = persons[present].sum(axis=1, min_count=6)
        complete = sums.notna()
        pref_checks[group] = {
            "complete_rows": int(complete.sum()),
            "rows_summing_to_one": int(np.isclose(sums[complete], 1.0, atol=1e-5).sum()),
            "rows_not_summing_to_one": int((~np.isclose(sums[complete], 1.0, atol=1e-5)).sum()),
            "incomplete_rows": int((~complete).sum()),
        }
    return pref_checks


def main():
    ap = argparse.ArgumentParser(description="Build deterministic GNWT-TM persona profiles")
    ap.add_argument("--input", required=True, help="Path to speed_dating_persons.csv")
    ap.add_argument("--out-dir", default="artifacts/02_personas")
    args = ap.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    persons = pd.read_csv(input_path)
    pref_checks = validate_source(persons)
    records = [build_person_record(row) for _, row in persons.iterrows()]
    personas = pd.DataFrame(records).sort_values("iid").reset_index(drop=True)

    # Final assertions: exactly one generated persona per source iid.
    assert len(personas) == len(persons), "Persona count differs from source person count"
    assert personas["iid"].is_unique, "Generated persona iid is not unique"
    assert personas["persona_text"].notna().all(), "Some persona_text values are missing"

    out_csv = out_dir / "personas.csv"
    personas.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # JSONL preview is convenient for inspecting one persona at a time.
    preview_path = out_dir / "personas_preview.jsonl"
    with preview_path.open("w", encoding="utf-8") as f:
        for _, row in personas.head(10).iterrows():
            item = {
                "iid": int(row["iid"]),
                "profile_for_llm": json.loads(row["profile_for_llm_json"]),
                "persona_text": row["persona_text"],
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    report = {
        "input_file": str(input_path),
        "input_shape": list(persons.shape),
        "output_file": str(out_csv),
        "n_persons": int(len(personas)),
        "n_unique_iid": int(personas["iid"].nunique()),
        "wave_count": int(personas["source_wave"].nunique()),
        "missing_persona_text": int(personas["persona_text"].isna().sum()),
        "mean_profile_completeness": float(personas["profile_completeness"].mean()),
        "pref_group_checks": pref_checks,
        "important_notes": [
            "No LLM was called in this step.",
            "No Big Five values were generated.",
            "goal/date/go_out/imprace/imprelig/exphappy remain numeric source codes.",
            "pref4 is preserved without interpretation pending codebook confirmation.",
            "gender and race are audit-only and excluded from the LLM persona profile and persona_text.",
        ],
    }
    report_path = out_dir / "persona_build_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("PERSONA BUILD COMPLETE")
    print(f"Input:                 {input_path}")
    print(f"Output:                {out_csv}")
    print(f"Persons:               {len(personas)}")
    print(f"Unique iid:            {personas['iid'].nunique()}")
    print(f"Waves:                 {personas['source_wave'].nunique()}")
    print(f"Mean profile complete: {personas['profile_completeness'].mean():.3f}")
    print(f"Report:                {report_path}")
    print(f"Preview:               {preview_path}")
    print("\nPreference group checks:")
    print(json.dumps(pref_checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
