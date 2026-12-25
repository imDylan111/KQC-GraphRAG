#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build Knowledge-Quality-Controlled (KQC) patient-to-KG queries.

This is deliberately a conservative, auditable transformation of the existing
DementiaHKG patient mappings:

  1. Remove diagnosis-level nodes (Alzheimer disease, Dementia) from the query.
  2. Remove always-on generic core genes/proteins (MAPT, APP, PSEN1/2, TREM2,
     GFAP, NEFL), which carry no patient-specific information.
  3. Remove APOE and re-add it only for APOE-e4 carriers (apoe >= 1).
  4. For AIBL, remove the constant Cognitive impairment node and re-add it only
     when MMSE <= 24 or CDR >= 0.5. AIBL's CDR->Dementia mapping is also removed.
  5. Keep the remaining thresholded clinical mappings (memory, NPI, comorbidity,
     etc.) and cap to the cohort sequence length.

The output has the same JSON schema as the original mapping, so it can be
consumed by the existing training notebooks without changing their loaders.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

COHORT_FILES = {
    "ADNI": (("AD.csv", 2), ("mci.csv", 1), ("normal.csv", 0)),
    "AIBL": (("AD.csv", 2), ("MCI.csv", 1), ("NC.csv", 0)),
    "NACC": (("NACC_ad.csv", 2), ("NACC_mci.csv", 1), ("NACC_normal.csv", 0)),
}
MAX_SEQ_LEN = {"ADNI": 35, "AIBL": 16, "NACC": 45}

LABEL_NODES = {"Alzheimer disease", "Dementia"}
GENERIC_GENES = {"MAPT", "APP", "PSEN1", "PSEN2", "TREM2", "GFAP", "NEFL"}


def numeric(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(number):
        return None
    return number


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--kg-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cohorts", default="ADNI,AIBL,NACC")
    parser.add_argument("--variant", choices=("full", "reduce"), default="full",
                        help="full=KQC reduce+patient-specific expansion; reduce=removal only")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cohort in [item.strip() for item in args.cohorts.split(",") if item.strip()]:
        source_path = args.kg_root / cohort / f"{cohort}-DementiaHKG-Entities.json"
        entity_path = args.kg_root / cohort / f"{cohort}-DementiaHKG-Entity2ID.json"
        with open(source_path, "r", encoding="utf-8") as handle:
            source = json.load(handle)
        with open(entity_path, "r", encoding="utf-8") as handle:
            entity2id = json.load(handle)

        frames = []
        for filename, _ in COHORT_FILES[cohort]:
            frame = pd.read_csv(args.data_root / cohort / filename)
            frames.append(frame)
        frame = pd.concat(frames, ignore_index=True)

        output = {}
        active_counts, coverage, apoe_added, cognitive_added = [], 0, 0, 0
        for _, row in frame.iterrows():
            filename = str(row["filename"]).strip()
            entry = source.get(filename, {})
            original = entry.get("input_nodes", []) if isinstance(entry, dict) else []

            # Keep order, drop diagnosis-level and generic nodes.
            nodes = []
            for node in original:
                if node in ("[PAD]", "", "nan"):
                    continue
                if node in LABEL_NODES or node in GENERIC_GENES or node == "APOE":
                    continue
                if cohort == "AIBL" and node == "Cognitive impairment":
                    continue
                if node not in nodes:
                    nodes.append(node)

            # APOE only for e4 carriers (full KQC only).
            apoe = numeric(row.get("apoe"))
            if args.variant == "full" and apoe is not None and apoe >= 1 and "APOE" in entity2id:
                if "APOE" not in nodes:
                    nodes.append("APOE")
                apoe_added += 1

            # AIBL's baseline Cognitive impairment was a constant core node.
            # Re-derive it from the actual cognitive scores (full KQC only).
            if args.variant == "full" and cohort == "AIBL":
                mmse = numeric(row.get("mmse"))
                cdr = numeric(row.get("cdr"))
                abnormal = (mmse is not None and mmse <= 24) or (cdr is not None and cdr >= 0.5)
                if abnormal and "Cognitive impairment" in entity2id and "Cognitive impairment" not in nodes:
                    nodes.append("Cognitive impairment")
                    cognitive_added += 1

            # Keep only nodes that actually exist in the cohort graph.
            nodes = [node for node in nodes if node in entity2id]
            nodes = nodes[:MAX_SEQ_LEN[cohort]]
            mask = [1] * len(nodes) + [0] * (MAX_SEQ_LEN[cohort] - len(nodes))
            nodes = nodes + ["[PAD]"] * (MAX_SEQ_LEN[cohort] - len(nodes))
            output[filename] = {"input_nodes": nodes, "attention_mask": mask}
            active_counts.append(sum(mask))
            coverage += int(sum(mask) > 0)

        suffix = "KQC" if args.variant == "full" else "KQC-Reduce"
        destination = args.out / f"{cohort}-{suffix}-Entities.json"
        destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        frequency = Counter(node for entry in output.values() for node in entry["input_nodes"] if node != "[PAD]")
        constant = [node for node, count in frequency.most_common() if count / max(len(output), 1) >= 0.9]
        row = {
            "cohort": cohort,
            "records": len(output),
            "mapped_records": int(coverage),
            "coverage_rate": round(coverage / max(len(output), 1), 4),
            "active_nodes_mean": round(sum(active_counts) / max(len(active_counts), 1), 3),
            "active_nodes_min": int(min(active_counts)) if active_counts else 0,
            "active_nodes_max": int(max(active_counts)) if active_counts else 0,
            "zero_node_records": int(len(output) - coverage),
            "unique_nodes": len(frequency),
            "constant_nodes_ge90": len(constant),
            "constant_nodes": constant,
            "label_nodes": sum(frequency.get(node, 0) for node in LABEL_NODES),
            "apoe_records": apoe_added,
            "aibl_cognitive_records": cognitive_added,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False, indent=2))

    pd.DataFrame(rows).to_csv(args.out / f"kqc_mapping_audit_{args.variant}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
