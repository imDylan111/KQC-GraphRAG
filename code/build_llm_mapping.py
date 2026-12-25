#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Augment KQC patient queries with the intermediate nodes of LLM-selected
mechanistic paths.

This is M7: the LLM does not replace the patient query; it adds a small number
of patient-specific gene/protein/pathway concepts. Label-level targets and
phenotype-only fallback paths are never added.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

MAX_SEQ_LEN = {"ADNI": 35, "AIBL": 16, "NACC": 45}


def record_key(filename: str) -> str:
    return hashlib.sha1(str(filename).encode("utf-8")).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True, choices=sorted(MAX_SEQ_LEN))
    parser.add_argument("--kqc-mapping", required=True, type=Path)
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--arbiter", required=True, type=Path)
    parser.add_argument("--entity2id", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    with args.kqc_mapping.open("r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    with args.entity2id.open("r", encoding="utf-8") as handle:
        entity2id = json.load(handle)
    arbiter = {}
    with args.arbiter.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            arbiter[record["record_key"]] = record
    path_records = {}
    with args.paths.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            path_records[str(record["filename"])] = {str(path["path_id"]): path for path in record.get("paths", [])}

    additions = 0
    output = {}
    for filename, entry in mapping.items():
        nodes = [node for node in entry.get("input_nodes", []) if node != "[PAD]" and node in entity2id]
        result = arbiter.get(record_key(filename), {})
        selected = sorted(result.get("selected", []), key=lambda item: -float(item.get("relevance", 0.0)))
        for item in selected:
            path = path_records.get(filename, {}).get(str(item.get("path_id")))
            if not path or path.get("tier") != "mechanistic":
                continue
            path_nodes = path.get("nodes", [])
            if len(path_nodes) != 3:
                continue
            middle = path_nodes[1]
            if middle in entity2id and middle not in nodes:
                nodes.append(middle)
                additions += 1
            if len(nodes) >= MAX_SEQ_LEN[args.cohort]:
                break
        nodes = nodes[:MAX_SEQ_LEN[args.cohort]]
        mask = [1] * len(nodes) + [0] * (MAX_SEQ_LEN[args.cohort] - len(nodes))
        nodes = nodes + ["[PAD]"] * (MAX_SEQ_LEN[args.cohort] - len(nodes))
        output[filename] = {"input_nodes": nodes, "attention_mask": mask}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"added {additions} LLM-selected mechanistic nodes; wrote {args.out}")


if __name__ == "__main__":
    main()
