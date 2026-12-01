#!/usr/bin/env python3
"""Validate GNWT-TM Speed Dating files and export fixed wave-based splits.

Expected input directory:
  speed_dating_clean.csv
  speed_dating_persons.csv
  wave_split_v2.csv

This script does NOT fit imputers/scalers and does NOT use labels to build features.
Those learned transformations must be fit inside each training fold later.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["wave", "iid", "pid"]
STRUCTURE = ["order", "position", "round", "condtn"]
LABELS = ["dec", "match", "dec_o"]
LEAK_EXACT = {
    "attr", "sinc", "intel", "fun", "amb", "shar", "like", "prob", "met",
    "attr_o", "sinc_o", "intel_o", "fun_o", "amb_o", "shar_o", "like_o", "prob_o", "met_o",
    "match_es", "satis_2", "length", "numdat_2", "you_call", "them_cal",
    "date_3", "numdat_3", "num_in_3",
}
LEAK_SUFFIX = ("_s", "_2", "_3")


def require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} thiếu các cột bắt buộc: {missing}")


def build_feature_list(df: pd.DataFrame) -> list[str]:
    banned = set(KEYS + STRUCTURE + LABELS)
    features = [
        c for c in df.columns
        if c not in banned
        and c not in LEAK_EXACT
        and not c.endswith(LEAK_SUFFIX)
    ]
    # Prevent accidental non-numeric fields from silently entering the first baseline.
    non_numeric = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(
            "Có đặc trưng không phải số cần quyết định mã hóa trước khi huấn luyện: "
            + ", ".join(non_numeric)
        )
    if not features:
        raise ValueError("Không tìm thấy feature hợp lệ.")
    return features


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="Thư mục chứa 3 CSV đầu vào")
    ap.add_argument("--out-dir", default="artifacts/01_split", help="Thư mục xuất kết quả")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dy_path = data_dir / "speed_dating_clean.csv"
    persons_path = data_dir / "speed_dating_persons.csv"
    split_path = data_dir / "wave_split_v2.csv"
    for p in (dy_path, persons_path, split_path):
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy: {p}")

    dy = pd.read_csv(dy_path)
    persons = pd.read_csv(persons_path)
    split = pd.read_csv(split_path)

    require_columns(dy, KEYS + STRUCTURE + LABELS, "speed_dating_clean.csv")
    require_columns(persons, ["iid", "wave"], "speed_dating_persons.csv")
    require_columns(split, ["wave", "role", "cv_fold"], "wave_split_v2.csv")

    # Normalize keys to integer for reliable joins.
    for df, cols, name in [
        (dy, ["wave", "iid", "pid"], "dyads"),
        (persons, ["iid", "wave"], "persons"),
        (split, ["wave"], "split"),
    ]:
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="raise").astype(int)

    # 1) Basic row and key integrity.
    duplicate_count = int(dy.duplicated(KEYS).sum())
    if duplicate_count:
        raise AssertionError(f"Có {duplicate_count} khóa (wave,iid,pid) bị trùng.")

    split_wave_count = int(split["wave"].duplicated().sum())
    if split_wave_count:
        raise AssertionError("wave_split_v2.csv có wave bị gán nhiều hơn một lần.")

    data_waves = set(dy["wave"].unique())
    split_waves = set(split["wave"].unique())
    if data_waves != split_waves:
        raise AssertionError(
            f"Wave không khớp. Chỉ có trong dữ liệu: {sorted(data_waves-split_waves)}; "
            f"chỉ có trong split: {sorted(split_waves-data_waves)}"
        )

    # 2) Check reverse direction within the SAME wave.
    observed = set(zip(dy["wave"], dy["iid"], dy["pid"]))
    missing_reverse = [
        (w, i, j) for w, i, j in observed if (w, j, i) not in observed
    ]
    if missing_reverse:
        raise AssertionError(
            f"Có {len(missing_reverse)} quyết định thiếu dòng ngược chiều trong cùng wave. "
            f"Ví dụ: {missing_reverse[:5]}"
        )

    # 3) Check match label consistency.
    lhs = pd.to_numeric(dy["match"], errors="coerce")
    rhs = pd.to_numeric(dy["dec"], errors="coerce") * pd.to_numeric(dy["dec_o"], errors="coerce")
    mismatch = int((lhs != rhs).sum())
    if mismatch:
        raise AssertionError(f"Có {mismatch} dòng không thỏa match = dec * dec_o.")

    # 4) Check each person belongs to exactly one split role.
    person_wave = persons[["iid", "wave"]].drop_duplicates()
    if person_wave["iid"].duplicated().any():
        raise AssertionError("Một iid xuất hiện ở nhiều wave trong bảng persons.")
    person_role = person_wave.merge(split[["wave", "role"]], on="wave", how="left", validate="many_to_one")
    if person_role["role"].isna().any():
        raise AssertionError("Có người không được gán role qua wave.")
    role_counts = person_role.groupby("iid")["role"].nunique()
    if (role_counts > 1).any():
        raise AssertionError("Có người xuất hiện ở nhiều role khác nhau.")

    # 5) Attach split metadata by wave and export untouched raw rows.
    meta_cols = [c for c in ["wave", "role", "cv_fold", "block", "condtn"] if c in split.columns]
    split_dy = dy.merge(split[meta_cols], on="wave", how="left", validate="many_to_one", suffixes=("", "_split"))
    if split_dy["role"].isna().any():
        raise AssertionError("Có dòng dyad chưa được gán role.")

    # 6) Build allowed feature list, excluding IDs, event structure, labels, post-event leakage.
    features = build_feature_list(dy)
    role_summary = {}
    for role in ["dev", "calibration", "test"]:
        part = split_dy[split_dy["role"].str.lower() == role].copy()
        if part.empty:
            raise AssertionError(f"Không có dòng nào trong role={role}.")
        part.to_csv(out_dir / f"{role}_rows.csv", index=False)
        role_summary[role] = {
            "n_directed_rows": int(len(part)),
            "n_undirected_dyads": int(len(part) // 2),
            "n_people": int(person_role.loc[person_role.role.str.lower() == role, "iid"].nunique()),
            "waves": sorted(int(x) for x in part["wave"].unique()),
            "positive_dec_rate": float(part["dec"].mean()),
        }

    # Export Dev CV folds separately; preprocessing must be fit inside each fold.
    dev = split_dy[split_dy["role"].str.lower() == "dev"]
    if "cv_fold" in dev.columns:
        for fold in sorted(dev["cv_fold"].dropna().unique()):
            dev[dev["cv_fold"] == fold].to_csv(out_dir / f"dev_fold_{int(fold)}_rows.csv", index=False)

    feature_info = {
        "target": "dec",
        "reverse_target_for_validation_only": "dec_o",
        "pair_target_for_validation_only": "match",
        "keys": KEYS,
        "excluded_event_structure": STRUCTURE,
        "excluded_label_columns": LABELS,
        "excluded_leak_exact": sorted(LEAK_EXACT),
        "excluded_leak_suffix": list(LEAK_SUFFIX),
        "features": features,
        "n_features": len(features),
        "note": "No imputation/scaling/one-hot fitting performed here. Fit FoldTransformer only on each training partition.",
    }
    (out_dir / "feature_spec.json").write_text(json.dumps(feature_info, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "input_shapes": {
            "dyads": list(dy.shape),
            "persons": list(persons.shape),
            "wave_split": list(split.shape),
        },
        "n_waves": int(dy.wave.nunique()),
        "n_people": int(persons.iid.nunique()),
        "n_directed_rows": int(len(dy)),
        "n_undirected_dyads": int(len(dy) // 2),
        "duplicate_keys": duplicate_count,
        "missing_reverse_directions": len(missing_reverse),
        "match_label_mismatches": mismatch,
        "person_role_overlap": int((role_counts > 1).sum()),
        "split_summary": role_summary,
        "dev_cv_folds": {
            str(int(f)): sorted(int(x) for x in dev.loc[dev.cv_fold == f, "wave"].unique())
            for f in sorted(dev.cv_fold.dropna().unique())
        },
        "feature_count": len(features),
    }
    (out_dir / "validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nĐã xuất kết quả vào: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
