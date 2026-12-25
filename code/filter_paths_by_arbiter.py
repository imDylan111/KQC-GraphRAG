#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Turn LLM-arbiter outputs into a path file for M5 training.

The arbiter outputs selected path IDs with relevance/conflict scores. This script
filters the original candidate paths to the selected ones, adds a `weight`
(relevance) and the structured LLM scores, and writes a JSONL file that
`train_kqc_demrkg.py --kg-mode paths` can consume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def record_key(filename: str) -> str:
    return hashlib.sha1(str(filename).encode("utf-8")).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--arbiter", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    arbiter = {}
    with args.arbiter.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            arbiter[record["record_key"]] = record

    selected_total = 0
    with args.paths.open("r", encoding="utf-8") as source, args.out.open("w", encoding="utf-8") as sink:
        for line in source:
            record = json.loads(line)
            key = record_key(record["filename"])
            llm = arbiter.get(key)
            selected = {}
            if llm:
                for item in llm.get("selected", []):
                    selected[str(item["path_id"])] = item
            kept = []
            for path in record.get("paths", []):
                info = selected.get(str(path.get("path_id")))
                if info is None:
                    continue
                path = dict(path)
                path["weight"] = float(info.get("relevance", 0.0))
                path["llm_support"] = info.get("support", {})
                path["llm_conflict"] = float(info.get("conflict", 0.0))
                path["llm_polarity"] = info.get("polarity", "neutral")
                path["llm_reason"] = info.get("reason", "")
                kept.append(path)
            kept.sort(key=lambda item: (-item.get("weight", 0.0), -float(item.get("score", 0.0))))
            record = dict(record)
            record["paths"] = kept
            record["num_candidates"] = len(record.get("paths", kept))
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            selected_total += len(kept)
    print(f"Selected paths: {selected_total}; wrote {args.out}")


if __name__ == "__main__":
    main()
