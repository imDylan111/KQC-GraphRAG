#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build patient-specific 2-hop subgraphs around KQC seed nodes.

- Seeds: KQC patient nodes.
- Retrieve up to 2-hop neighbors, prioritizing mechanistic relations.
- Remove diagnosis-label nodes to avoid label leakage.
- Save one variable-size graph per patient as a PyTorch file.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import torch

# Mechanistic relations first; disease/phenotype relations are still allowed
# when the seed has no protein/pathway neighbor.
RELATION_PRIORITY = {
    "protein_protein": 0,
    "pathway_protein": 1,
    "bioprocess_protein": 2,
    "molfunc_protein": 3,
    "cellcomp_protein": 4,
    "anatomy_protein_present": 5,
    "disease_protein": 6,
    "phenotype_protein": 7,
    "pathway_pathway": 8,
    "bioprocess_bioprocess": 9,
    "molfunc_molfunc": 10,
    "cellcomp_cellcomp": 11,
    "anatomy_anatomy": 12,
    "phenotype_phenotype": 13,
    "disease_disease": 14,
    "disease_phenotype_positive": 15,
    "disease_phenotype_negative": 16,
}
LABEL_NODES = {"Alzheimer disease", "Dementia", "Mild cognitive impairment", "MCI"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--entity2id", required=True, type=Path)
    parser.add_argument("--relation2id", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-nodes", type=int, default=16)
    parser.add_argument("--first-hop", type=int, default=4)
    parser.add_argument("--second-hop", type=int, default=2)
    args = parser.parse_args()

    import pandas as pd

    import json

    with args.entity2id.open("r", encoding="utf-8") as handle:
        entity2id = json.load(handle)
    with args.relation2id.open("r", encoding="utf-8") as handle:
        relation2id = json.load(handle)
    with args.mapping.open("r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    embeddings = torch.from_numpy(__import__("numpy").load(args.embeddings)).float()
    graph = pd.read_csv(args.graph)
    adjacency = collections.defaultdict(list)
    for row in graph.itertuples(index=False):
        head, relation, tail = str(row[0]), str(row[1]), str(row[2])
        if head in LABEL_NODES or tail in LABEL_NODES:
            continue
        if str(relation).startswith("anatomy_"):
            continue
        adjacency[head].append((tail, relation))
        adjacency[tail].append((head, relation))

    def ranked_neighbors(node, limit):
        pairs = adjacency.get(node, [])
        pairs = sorted(pairs, key=lambda item: (RELATION_PRIORITY.get(item[1], 99), item[0]))
        seen = set()
        output = []
        for neighbor, relation in pairs:
            if neighbor in seen or neighbor in LABEL_NODES:
                continue
            seen.add(neighbor)
            output.append((neighbor, relation))
            if len(output) >= limit:
                break
        return output

    records = []
    covered = 0
    for filename, entry in mapping.items():
        seeds = [node for node in entry.get("input_nodes", []) if node in entity2id and node not in LABEL_NODES]
        if not seeds:
            records.append({"filename": filename, "nodes": [], "edges": [], "seed_indices": []})
            continue
        local = list(dict.fromkeys(seeds))[:args.max_nodes]
        frontier = list(local)
        # first hop
        first_nodes = set()
        for node in frontier[:len(seeds)]:
            for neighbor, _ in ranked_neighbors(node, args.first_hop):
                if len(local) >= args.max_nodes:
                    break
                if neighbor not in local:
                    local.append(neighbor)
                    first_nodes.add(neighbor)
        # second hop
        for node in sorted(first_nodes)[:8]:
            if len(local) >= args.max_nodes:
                break
            for neighbor, _ in ranked_neighbors(node, args.second_hop):
                if len(local) >= args.max_nodes:
                    break
                if neighbor not in local:
                    local.append(neighbor)
        index = {node: i for i, node in enumerate(local)}
        edges = []
        for node in local:
            for neighbor, relation in adjacency.get(node, []):
                if neighbor in index:
                    edges.append((index[node], index[neighbor], relation))
        seed_indices = [index[node] for node in seeds if node in index]
        records.append({"filename": filename, "nodes": local, "edges": edges,
                        "seed_indices": seed_indices})
        covered += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cohort": args.cohort, "entity2id": entity2id,
                "relation2id": relation2id, "embeddings": embeddings,
                "records": records}, args.out)
    print(f"wrote {args.out}; subgraphs={covered}/{len(mapping)}; "
          f"mean_nodes={sum(len(r['nodes']) for r in records)/len(records):.2f}")


if __name__ == "__main__":
    main()
