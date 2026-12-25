#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
KG quality audit for the KG2026B project.

Reads the prepared cohort CSVs and the DementiaHKG patient mappings, and reports:
  - record / patient counts and class distribution
  - active KG nodes per patient, constant nodes, label-node prevalence
  - 2-hop path counts from patient seeds to disease/phenotype targets

It does NOT read MRI volumes, so it is fast and CPU-only.
Requires: pandas.

Example (from the repository root):
  python code/kg_quality_audit.py \\
    --data-root data/KG4_data \\
    --kg-root data/AD_KG/KG_graph/DemRKGL \\
    --out audit
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

COHORT_FILES = {
    "ADNI": (("AD.csv", 2), ("mci.csv", 1), ("normal.csv", 0)),
    "AIBL": (("AD.csv", 2), ("MCI.csv", 1), ("NC.csv", 0)),
    "NACC": (("NACC_ad.csv", 2), ("NACC_mci.csv", 1), ("NACC_normal.csv", 0)),
    "PPMI": (("PD1.csv", 0), ("control.csv", 1), ("prodromal.csv", 3), ("swedd.csv", 2)),
}

# Nodes that encode the diagnosis itself. They must not be used as patient-query
# seeds; they are only candidate endpoints during retrieval.
LABEL_NODES = {"Alzheimer disease", "Dementia"}
TARGET_NODES = {"Alzheimer disease", "Dementia", "Cognitive impairment"}


def patient_id(cohort: str, row: pd.Series) -> str:
    name = str(row.get("filename", ""))
    if cohort == "ADNI":
        match = re.match(r"(?:ADNI_)?(\d{3}_S_\d{4})(?:_|\.)", name)
        if match:
            return match.group(1)
    if cohort == "AIBL":
        match = re.match(r"AIBL_(\d+)(?:_|\.)", name)
        if match:
            return "AIBL_" + match.group(1)
    for column in {"ADNI": ("PTID", "RID"), "AIBL": ("Subject", "RID"),
                   "NACC": ("NACCID", "ID"), "PPMI": ("Subject", "PATNO")}[cohort]:
        value = row.get(column)
        if pd.notna(value) and str(value).strip():
            return str(value).strip().split(".")[0]
    return name


def load_cohort(data_root: Path, cohort: str) -> pd.DataFrame:
    frames = []
    for filename, label in COHORT_FILES[cohort]:
        frame = pd.read_csv(data_root / cohort / filename)
        frame["_label"] = label
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def load_mapping(kg_root: Path, cohort: str):
    path = kg_root / cohort / f"{cohort}-DementiaHKG-Entities.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_graph(kg_root: Path, cohort: str):
    path = kg_root / cohort / f"{cohort}-DementiaHKG-G.csv"
    if not path.exists():
        return None, None
    graph = pd.read_csv(path)
    adjacency = defaultdict(list)
    for head, relation, tail in graph[["head", "relation", "tail"]].itertuples(index=False):
        adjacency[str(head)].append((str(relation), str(tail)))
    return graph, adjacency


def active_nodes(entry: dict) -> list[str]:
    nodes = entry.get("input_nodes", []) if isinstance(entry, dict) else []
    return [str(node) for node in nodes if str(node) not in ("[PAD]", "", "nan")]


def path_stats(mapping: dict, adjacency, max_hops: int = 2):
    """Count distinct seed -> target paths of length 1..max_hops (default 2)."""
    if adjacency is None:
        return None
    counts = []
    found_any = 0
    for entry in mapping.values():
        seeds = set(active_nodes(entry))
        paths = set()
        frontier = {(seed, (seed,)) for seed in seeds}
        for _ in range(max_hops):
            nxt = set()
            for current, trace in frontier:
                for relation, tail in adjacency.get(current, []):
                    new_trace = trace + (tail,)
                    if tail in TARGET_NODES:
                        paths.add((trace[-1], relation, tail))
                    # simple path extension, no repeated node
                    if tail not in trace and len(new_trace) < max_hops + 1:
                        nxt.add((tail, new_trace))
            frontier = nxt
        counts.append(len(paths))
        found_any += int(bool(paths))
    counts = pd.Series(counts, dtype="float64")
    return {
        "patients_with_paths": found_any,
        "path_median": float(counts.median()) if len(counts) else 0.0,
        "path_mean": float(counts.mean()) if len(counts) else 0.0,
        "path_max": int(counts.max()) if len(counts) else 0,
    }


def audit_cohort(data_root: Path, kg_root: Path, cohort: str, include_paths: bool):
    frame = load_cohort(data_root, cohort)
    frame["_patient"] = frame.apply(lambda row: patient_id(cohort, row), axis=1)
    mapping = load_mapping(kg_root, cohort) or {}
    graph, adjacency = load_graph(kg_root, cohort) if include_paths else (None, None)

    node_lists = [active_nodes(entry) for entry in mapping.values()]
    node_counts = [len(nodes) for nodes in node_lists]
    frequency = Counter(node for nodes in node_lists for node in nodes)
    n_mapped = max(len(node_lists), 1)
    constant_nodes = [node for node, count in frequency.most_common() if count / n_mapped >= 0.9]
    label_hits = {
        node: frequency.get(node, 0) for node in sorted(LABEL_NODES)
    }
    entropy = []
    for nodes in node_lists:
        if not nodes:
            entropy.append(0.0)
            continue
        probabilities = [count / len(nodes) for count in Counter(nodes).values()]
        entropy.append(-sum(p * math.log(p + 1e-12) for p in probabilities))

    result = {
        "cohort": cohort,
        "records": int(len(frame)),
        "patients": int(frame["_patient"].nunique()),
        "class_counts": {int(k): int(v) for k, v in frame["_label"].value_counts().sort_index().items()},
        "mapping_records": len(mapping),
        "active_node_median": float(pd.Series(node_counts).median()) if node_counts else 0.0,
        "active_node_mean": float(pd.Series(node_counts).mean()) if node_counts else 0.0,
        "active_node_min": int(min(node_counts)) if node_counts else 0,
        "active_node_max": int(max(node_counts)) if node_counts else 0,
        "zero_node_records": int(sum(count == 0 for count in node_counts)),
        "unique_nodes": len(frequency),
        "constant_nodes_90pct": len(constant_nodes),
        "constant_node_examples": constant_nodes[:15],
        "label_node_hits": label_hits,
        "label_node_rate": {k: (v / n_mapped if n_mapped else 0.0) for k, v in label_hits.items()},
        "node_entropy_mean": float(sum(entropy) / len(entropy)) if entropy else 0.0,
    }
    if include_paths:
        result.update(path_stats(mapping, adjacency, max_hops=2))
    result["_mapping"] = mapping
    result["_frame"] = frame
    result["_node_lists"] = node_lists
    return result


def write_report(results, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in results:
        rows.append({
            "cohort": item["cohort"],
            "records": item["records"],
            "patients": item["patients"],
            "NC": item["class_counts"].get(0, 0),
            "MCI": item["class_counts"].get(1, 0),
            "AD": item["class_counts"].get(2, 0),
            "active_nodes_median": round(item["active_node_median"], 2),
            "active_nodes_mean": round(item["active_node_mean"], 2),
            "zero_node_records": item["zero_node_records"],
            "unique_nodes": item["unique_nodes"],
            "constant_nodes_ge90pct": item["constant_nodes_90pct"],
            "label_Alzheimer_rate": round(item["label_node_rate"].get("Alzheimer disease", 0), 3),
            "label_Dementia_rate": round(item["label_node_rate"].get("Dementia", 0), 3),
            "node_entropy_mean": round(item["node_entropy_mean"], 3),
            "patients_with_2hop_paths": item.get("patients_with_paths"),
            "path_median": round(item["path_median"], 1) if item.get("path_median") is not None else None,
            "path_max": item.get("path_max"),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "audit_summary.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# KG quality audit",
        "",
        "Generated by `kg_quality_audit.py`. Counts are computed from the prepared cohort CSVs and",
        "the DementiaHKG patient mappings. `label_*_rate` is the fraction of mapped records whose",
        "patient query contains the diagnosis-level node.",
        "",
        "| cohort | records | patients | NC | MCI | AD | active nodes median | zero-node records | unique nodes | constant nodes (>=90%) | Alzheimer disease in query | Dementia in query | mean node entropy | patients with 2-hop paths | median paths |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['cohort']} | {row['records']} | {row['patients']} | {row['NC']} | {row['MCI']} | {row['AD']} | "
            f"{row['active_nodes_median']:.1f} | {row['zero_node_records']} | {row['unique_nodes']} | "
            f"{row['constant_nodes_ge90pct']} | {row['label_Alzheimer_rate']:.0%} | {row['label_Dementia_rate']:.0%} | "
            f"{row['node_entropy_mean']:.2f} | {row['patients_with_2hop_paths']} | {row['path_median']} |"
        )

    lines.extend(["", "## Per-cohort details", ""])
    for item in results:
        lines.extend([
            f"### {item['cohort']}",
            "",
            f"- Records / unique patients: {item['records']} / {item['patients']}",
            f"- Active KG nodes per record: median={item['active_node_median']}, mean={item['active_node_mean']:.2f}, range={item['active_node_min']}–{item['active_node_max']}",
            f"- Records with zero active nodes: {item['zero_node_records']}",
            f"- Constant nodes (>=90% of records): {item['constant_node_examples']}",
            f"- Label nodes in query: {item['label_node_hits']}",
        ])
        if item.get("path_median") is not None:
            lines.append(
                f"- 2-hop paths to targets: {item['patients_with_paths']}/{item['mapping_records']} records have at least one; "
                f"median={item['path_median']:.1f}, mean={item['path_mean']:.1f}, max={item['path_max']}"
            )
        lines.append("")
    (out_dir / "audit_report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--kg-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cohorts", default="ADNI,AIBL,NACC")
    parser.add_argument("--skip-paths", action="store_true")
    args = parser.parse_args()

    results = []
    for cohort in [c.strip() for c in args.cohorts.split(",") if c.strip()]:
        if cohort not in COHORT_FILES:
            raise ValueError(f"Unknown cohort: {cohort}")
        print(f"[audit] {cohort} ...")
        results.append(audit_cohort(args.data_root, args.kg_root, cohort, not args.skip_paths))

    summary = write_report(results, args.out)
    print(summary.to_string(index=False))
    print(f"\nWrote: {args.out / 'audit_report.md'}")
    print(f"Wrote: {args.out / 'audit_summary.csv'}")


if __name__ == "__main__":
    main()
