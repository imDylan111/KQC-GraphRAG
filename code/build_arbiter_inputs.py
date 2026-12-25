#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build de-identified patient-context + candidate-path records for the LLM arbiter.

The output is local JSONL. The LLM prompt must never include the patient's
diagnosis, the `NC/MCI/AD/DE/COG` label columns, or the patient filename.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

COHORT_FILES = {
    "ADNI": (("AD.csv", 2), ("mci.csv", 1), ("normal.csv", 0)),
    "AIBL": (("AD.csv", 2), ("MCI.csv", 1), ("NC.csv", 0)),
    "NACC": (("NACC_ad.csv", 2), ("NACC_mci.csv", 1), ("NACC_normal.csv", 0)),
}
CONTEXT_COLUMNS = ["age", "gender", "apoe", "mmse", "moca", "cdr", "cdrSum", "gds", "lm_imm", "lm_del"]


def record_key(filename: str) -> str:
    return hashlib.sha1(filename.encode("utf-8")).hexdigest()[:16]


def clean(value):
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text.lower() in ("", "nan", "none"):
        return None
    if text.lower() in ("-4", "-1"):
        return None
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohorts", default="ADNI,AIBL,NACC")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--paths-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for cohort in [item.strip() for item in args.cohorts.split(",") if item.strip()]:
        frames = [pd.read_csv(args.data_root / cohort / filename, keep_default_na=False)
                  for filename, _ in COHORT_FILES[cohort]]
        rows = pd.concat(frames, ignore_index=True)
        rows["_filename"] = rows["filename"].astype(str)
        context_by_file = rows.set_index("_filename").to_dict(orient="index")

        count = 0
        with (args.paths_dir / f"paths_{cohort}.jsonl").open(encoding="utf-8") as source, \
                (args.out / f"arbiter_inputs_{cohort}.jsonl").open("w", encoding="utf-8") as sink:
            for line in source:
                record = json.loads(line)
                path_record = context_by_file.get(str(record["filename"]))
                if path_record is None:
                    continue
                context = {}
                for column in CONTEXT_COLUMNS:
                    if column in path_record:
                        context[column] = clean(path_record.get(column))
                # The LLM never sees the diagnosis or the file name. The seed list
                # is already observed clinical concepts, not a diagnosis.
                payload = {
                    "record_key": record_key(str(record["filename"])),
                    "cohort": cohort,
                    "context": context,
                    "observed_kg_concepts": record.get("seeds", []),
                    "candidate_paths": record.get("paths", []),
                }
                sink.write(json.dumps(payload, ensure_ascii=False) + "\n")
                count += 1
        print(f"{cohort}: wrote {count} arbiter inputs")


if __name__ == "__main__":
    main()
