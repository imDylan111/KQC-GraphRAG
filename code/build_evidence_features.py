#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Convert LLM arbiter outputs into a fixed-size evidence vector per patient.

These features are appended to the ordinary EHR/MRI/BIO features for M6. The
final classifier still trains normally; the LLM is a knowledge evidence
auditor, not the final diagnosis model.

Feature vector (9):
  has_evidence, coverage, selected_count/5, mean_relevance, mean_conflict,
  max_support_AD, max_support_MCI, max_support_NC, mechanistic_ratio
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

COHORT_FILES = {
    "ADNI": ("AD.csv", "mci.csv", "normal.csv"),
    "AIBL": ("AD.csv", "MCI.csv", "NC.csv"),
    "NACC": ("NACC_ad.csv", "NACC_mci.csv", "NACC_normal.csv"),
}


def record_key(filename: str) -> str:
    return hashlib.sha1(filename.encode("utf-8")).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True, choices=sorted(COHORT_FILES))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--arbiter-inputs", required=True, type=Path)
    parser.add_argument("--arbiter-outputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    filenames = []
    for filename in COHORT_FILES[args.cohort]:
        frame = pd.read_csv(args.data_root / args.cohort / filename, keep_default_na=False)
        filenames.extend(frame["filename"].astype(str).tolist())

    inputs = {}
    with args.arbiter_inputs.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            inputs[record["record_key"]] = record
    outputs = {}
    with args.arbiter_outputs.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            outputs[record["record_key"]] = record

    features = []
    for filename in filenames:
        key = record_key(filename)
        source = inputs.get(key, {})
        result = outputs.get(key, {})
        candidates = source.get("candidate_paths", [])
        selected = result.get("selected", [])
        candidate_by_id = {str(path.get("path_id")): path for path in candidates}
        count = len(selected)
        if count:
            relevance = np.mean([float(item.get("relevance", 0.0)) for item in selected])
            conflict = np.mean([float(item.get("conflict", 0.0)) for item in selected])
            support = {label: max(float(item.get("support", {}).get(label, 0.0)) for item in selected)
                       for label in ("AD", "MCI", "NC")}
            mechanistic = np.mean([
                1.0 if candidate_by_id.get(str(item.get("path_id")), {}).get("tier") == "mechanistic" else 0.0
                for item in selected
            ])
            coverage = min(1.0, count / max(len(candidates), 1))
            features.append([
                1.0, coverage, min(1.0, count / 5.0), relevance, conflict,
                support["AD"], support["MCI"], support["NC"], mechanistic,
            ])
        else:
            features.append([0.0] * 9)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        features=np.asarray(features, dtype=np.float32),
        filenames=np.asarray(filenames, dtype=str),
        record_keys=np.asarray([record_key(name) for name in filenames], dtype=str),
    )
    print(f"wrote {args.out} shape={np.asarray(features).shape}")


if __name__ == "__main__":
    main()
