#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Retrieve and deterministically rank patient-specific KG paths.

For each KQC patient query, enumerate 1- and 2-hop directed paths from the query
seeds to candidate disease/phenotype targets, then keep a compact top-K set.
The LLM arbiter (next stage) receives only this small candidate set.

Targets:
  AD  : Alzheimer disease, Dementia
  MCI : Cognitive impairment
  NC  : no positive node (the absence of evidence is represented by the empty
        path set; the downstream gate learns to down-weight it).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

TARGETS = {
    "Alzheimer disease": "AD",
    "Dementia": "AD",
    "Cognitive impairment": "MCI",
}

RELATION_QUALITY = {
    "disease_phenotype_positive": 1.00,
    "disease_phenotype_negative": 0.95,
    "disease_protein": 0.95,
    "phenotype_protein": 0.90,
    "disease_disease": 0.90,
    "protein_protein": 0.65,
    "bioprocess_protein": 0.60,
    "pathway_protein": 0.60,
    "phenotype_phenotype": 0.55,
    "anatomy_protein_present": 0.35,
    "anatomy_protein_absent": 0.35,
    "cellcomp_protein": 0.30,
    "molfunc_protein": 0.30,
    "anatomy_anatomy": 0.25,
    "cellcomp_cellcomp": 0.25,
    "molfunc_molfunc": 0.25,
}
ENDPOINT_PRIOR = {"AD": 1.00, "MCI": 0.85}
TARGET_DEGREE_PENALTY = 0.15
MIDDLE_TYPE_PRIOR = {
    "gene/protein": 1.00,
    "biological_process": 0.90,
    "pathway": 0.90,
    "anatomy": 0.55,
    "cellular_component": 0.50,
    "molecular_function": 0.50,
    "effect/phenotype": 0.35,
    "disease": 0.25,
}
MECHANISTIC_TYPES = {"gene/protein", "biological_process", "pathway"}


def quality(relation: str) -> float:
    return RELATION_QUALITY.get(relation, 0.40)


def score_path(nodes, relations, label, degree, seed_frequency) -> float:
    base = 1.0
    for relation in relations:
        base *= quality(relation)
    endpoint = nodes[-1]
    seed = nodes[0]
    degree_penalty = 1.0 / (1.0 + TARGET_DEGREE_PENALTY * math.log1p(degree.get(endpoint, 0)))
    seed_penalty = 1.0 / (1.0 + 0.10 * math.log1p(degree.get(seed, 0)))
    # Rare, informative seeds should outrank generic symptoms when the relation
    # pattern is otherwise identical.
    seed_weight = 1.0 / (1.0 + 0.30 * math.log1p(seed_frequency.get(seed, 0)))
    middle_penalty = 1.0
    if len(nodes) == 3:
        middle_penalty = 1.0 / (1.0 + 0.20 * math.log1p(degree.get(nodes[1], 0)))
    return base * ENDPOINT_PRIOR[label] * degree_penalty * seed_penalty * seed_weight * middle_penalty


def build_index(graph_path: Path, subgraph_path: Path | None = None):
    graph = pd.read_csv(graph_path)
    adjacency = defaultdict(list)
    degree = Counter()
    for head, relation, tail in graph[["head", "relation", "tail"]].itertuples(index=False):
        adjacency[str(head)].append((str(relation), str(tail)))
        degree[str(head)] += 1
        degree[str(tail)] += 1
    node_types = {}
    if subgraph_path is not None and subgraph_path.is_file():
        subgraph = pd.read_csv(subgraph_path, low_memory=False)
        for name, kind in subgraph[["x_name", "x_type"]].itertuples(index=False):
            node_types[str(name)] = str(kind)
        for name, kind in subgraph[["y_name", "y_type"]].itertuples(index=False):
            node_types[str(name)] = str(kind)
    return graph, adjacency, degree, node_types


def enumerate_paths(seeds, adjacency, degree, seed_frequency, node_types,
                    allowed_middle_types, min_hops=2, max_hops=2):
    candidates = {}
    for seed in seeds:
        if seed in TARGETS:
            # Do not treat the query seed itself as a zero-length target path.
            pass
        for relation, node in adjacency.get(seed, ()):
            if node in TARGETS and min_hops <= 1:
                key = (seed, (relation,), (node,), node)
                candidates[key] = score_path((seed, node), (relation,), TARGETS[node], degree, seed_frequency)
            if max_hops >= 2 and node not in seeds and node not in TARGETS:
                if allowed_middle_types and node_types.get(node) not in allowed_middle_types:
                    continue
                middle_type_prior = MIDDLE_TYPE_PRIOR.get(node_types.get(node), 0.50)
                for relation2, node2 in adjacency.get(node, ()):
                    if node2 in TARGETS and node2 != seed:
                        key = (seed, (relation, relation2), (node,), node2)
                        candidates[key] = score_path((seed, node, node2), (relation, relation2),
                                                     TARGETS[node2], degree, seed_frequency) * middle_type_prior
    return candidates


def select_diverse(candidates, top_k, node_types, max_phenotype=6,
                   max_per_seed_target=3, max_per_relation_pattern=4):
    ordered = sorted(candidates.items(), key=lambda item: (-item[1], item[0][0], item[0][3]))

    def tier_of(item):
        (seed, relations, internals, endpoint), _ = item
        middle_type = node_types.get(internals[0]) if internals else None
        return "mechanistic" if middle_type in MECHANISTIC_TYPES else "phenotype"

    def choose(items, limit):
        chosen = []
        seed_target = Counter()
        relation_pattern = Counter()
        for item in items:
            (seed, relations, internals, endpoint), score = item
            pattern = (tuple(relations), endpoint)
            if seed_target[(seed, endpoint)] >= max_per_seed_target:
                continue
            if relation_pattern[pattern] >= max_per_relation_pattern:
                continue
            chosen.append(item)
            seed_target[(seed, endpoint)] += 1
            relation_pattern[pattern] += 1
            if len(chosen) >= limit:
                break
        return chosen

    mechanistic = choose([item for item in ordered if tier_of(item) == "mechanistic"], top_k)
    remaining = max(0, top_k - len(mechanistic))
    phenotype = choose([item for item in ordered if tier_of(item) == "phenotype"],
                       min(max_phenotype, remaining))
    return sorted(mechanistic + phenotype, key=lambda item: -item[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohorts", default="ADNI,AIBL,NACC")
    parser.add_argument("--mapping-dir", required=True, type=Path)
    parser.add_argument("--kg-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-phenotype", type=int, default=3,
                        help="Maximum number of non-mechanistic fallback paths")
    parser.add_argument("--min-hops", type=int, default=2, choices=(1, 2))
    parser.add_argument("--allowed-middle-types", default="",
                        help="Comma-separated node types allowed at the middle of 2-hop paths; empty=all")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for cohort in [c.strip() for c in args.cohorts.split(",") if c.strip()]:
        mapping_path = args.mapping_dir / f"{cohort}-KQC-Entities.json"
        graph_path = args.kg_root / cohort / f"{cohort}-DementiaHKG-G.csv"
        subgraph_path = args.kg_root / cohort / f"{cohort}_DementiaHKG_PrimeKG_Sub.csv"
        with open(mapping_path, "r", encoding="utf-8") as handle:
            mapping = json.load(handle)
        graph, adjacency, degree, node_types = build_index(graph_path, subgraph_path)
        allowed_middle_types = {item.strip() for item in args.allowed_middle_types.split(",") if item.strip()}
        seed_frequency = Counter(
            node for entry in mapping.values()
            for node in entry.get("input_nodes", []) if node != "[PAD]"
        )

        output_path = args.out / f"paths_{cohort}.jsonl"
        counts = []
        kept_counts = []
        with output_path.open("w", encoding="utf-8") as sink:
            for filename, entry in mapping.items():
                seeds = [node for node in entry.get("input_nodes", []) if node != "[PAD]"]
                candidates = enumerate_paths(seeds, adjacency, degree, seed_frequency, node_types,
                                             allowed_middle_types, min_hops=args.min_hops, max_hops=2)
                ordered = select_diverse(candidates, args.top_k, node_types,
                                         max_phenotype=args.max_phenotype)
                paths = []
                for index, ((seed, relations, internals, endpoint), score) in enumerate(ordered, start=1):
                    nodes = [seed, *internals, endpoint]
                    middle_type = node_types.get(nodes[1]) if len(nodes) == 3 else None
                    paths.append({
                        "path_id": f"P{index:03d}",
                        "seed": seed,
                        "nodes": nodes,
                        "relations": list(relations),
                        "target": endpoint,
                        "label": TARGETS[endpoint],
                        "middle_type": middle_type,
                        "tier": "mechanistic" if middle_type in MECHANISTIC_TYPES else "phenotype",
                        "score": round(float(score), 6),
                    })
                record = {
                    "cohort": cohort,
                    "filename": filename,
                    "seeds": seeds,
                    "targets": sorted(set(TARGETS)),
                    "num_candidates": len(candidates),
                    "paths": paths,
                }
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts.append(len(candidates))
                kept_counts.append(len(paths))
        summary = {
            "cohort": cohort,
            "records": len(mapping),
            "records_with_candidates": int(sum(count > 0 for count in counts)),
            "candidates_mean": round(sum(counts) / max(len(counts), 1), 2),
            "candidates_max": int(max(counts)) if counts else 0,
            "kept_mean": round(sum(kept_counts) / max(len(kept_counts), 1), 2),
            "kept_total": int(sum(kept_counts)),
            "top_k": args.top_k,
        }
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    pd.DataFrame(summaries).to_csv(args.out / "path_retrieval_summary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
