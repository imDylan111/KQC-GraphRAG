#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run the LLM evidence arbiter against an OpenAI-compatible local vLLM server.

Input: arbiter_inputs_<cohort>.jsonl from build_arbiter_inputs.py
Output: arbiter_outputs_<cohort>.jsonl with structured path evidence.

The LLM never receives the diagnosis label or patient filename. The final
classifier is trained separately from these structured evidence scores; the LLM
is an evidence auditor, not the final diagnosis model.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import threading
import time
from pathlib import Path

import requests

SYSTEM_PROMPT = """You are a biomedical knowledge-graph evidence auditor.
Use ONLY the patient context and candidate paths provided.
Do not invent nodes, relations, or facts.
Do not give a final diagnosis; only score the candidate evidence.
Return a single valid JSON object and nothing else."""

USER_TEMPLATE = """Patient context (diagnosis is NOT provided):
{context}
Observed patient KG concepts:
{concepts}

Candidate paths (each path has an id, nodes, relations, target and tier):
{paths}

Task:
For each selected path, assign:
- relevance: 0 to 1
- support: object with AD, MCI, NC scores from 0 to 1
- conflict: 0 to 1 (evidence conflicts with the patient context or with other evidence)
- polarity: "support", "oppose", or "neutral"
Return at most 8 selected paths. Prefer mechanistic paths over phenotype-only paths.
If no path is informative, return selected=[] and insufficient_evidence=true.

JSON schema:
{{"selected":[{{"path_id":"P001","relevance":0.8,"support":{{"AD":0.7,"MCI":0.2,"NC":0.1}},"conflict":0.1,"polarity":"support","reason":"short reason"}}],"insufficient_evidence":false}}"""


def strip_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object found")
    return json.loads(text[start:end + 1])


def format_prompt(record):
    context = json.dumps(record.get("context", {}), ensure_ascii=False, sort_keys=True)
    concepts = ", ".join(record.get("observed_kg_concepts", [])) or "(none)"
    path_lines = []
    for path in record.get("candidate_paths", []):
        nodes = " -> ".join(path.get("nodes", []))
        relations = " / ".join(path.get("relations", []))
        path_lines.append(
            f"{path.get('path_id')}: {nodes} | relations={relations} | target={path.get('target')} "
            f"| tier={path.get('tier')} | score={path.get('score')}"
        )
    paths = "\n".join(path_lines) if path_lines else "(no candidate paths)"
    return USER_TEMPLATE.format(context=context, concepts=concepts, paths=paths)


def validate_output(payload, valid_ids, max_selected=8):
    selected = payload.get("selected", [])
    if not isinstance(selected, list):
        raise ValueError("selected is not a list")
    if len(selected) > max_selected:
        raise ValueError(f"too many selected paths: {len(selected)}")
    clean = []
    for item in selected:
        if not isinstance(item, dict):
            raise ValueError("selected item is not an object")
        path_id = str(item.get("path_id", ""))
        if path_id not in valid_ids:
            raise ValueError(f"hallucinated path id: {path_id}")
        support = item.get("support", {})
        if not isinstance(support, dict):
            raise ValueError("support is not an object")
        clean_support = {}
        for label in ("AD", "MCI", "NC"):
            value = float(support.get(label, 0.0))
            clean_support[label] = min(1.0, max(0.0, value))
        clean.append({
            "path_id": path_id,
            "relevance": min(1.0, max(0.0, float(item.get("relevance", 0.0)))),
            "support": clean_support,
            "conflict": min(1.0, max(0.0, float(item.get("conflict", 0.0)))),
            "polarity": str(item.get("polarity", "neutral")),
            "reason": str(item.get("reason", ""))[:500],
        })
    return {
        "selected": clean,
        "insufficient_evidence": bool(payload.get("insufficient_evidence", False)),
    }


def call_arbiter(record, base_url, model, api_key, timeout, temperature, max_tokens):
    prompt = format_prompt(record)
    request_payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    started = time.time()
    response = requests.post(
        base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=request_payload,
        timeout=timeout,
    )
    response.raise_for_status()
    body = response.json()
    content = body["choices"][0]["message"]["content"]
    valid_ids = {str(path.get("path_id")) for path in record.get("candidate_paths", [])}
    parsed = validate_output(strip_json(content), valid_ids)
    usage = body.get("usage", {})
    return {
        "record_key": record.get("record_key"),
        "cohort": record.get("cohort"),
        **parsed,
        "prompt_hash": hashlib.sha1(prompt.encode("utf-8")).hexdigest(),
        "usage": {
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
        },
        "latency_sec": round(time.time() - started, 4),
        "model": model,
        "fallback": False,
    }


def fallback_output(record, reason):
    paths = record.get("candidate_paths", [])
    selected = []
    for path in paths[:5]:
        label = path.get("label")
        support = {"AD": 0.0, "MCI": 0.0, "NC": 0.0}
        if label in support:
            support[label] = 0.5
        selected.append({
            "path_id": path.get("path_id"),
            "relevance": 0.5,
            "support": support,
            "conflict": 0.5,
            "polarity": "neutral",
            "reason": "deterministic fallback",
        })
    return {
        "record_key": record.get("record_key"),
        "cohort": record.get("cohort"),
        "selected": selected,
        "insufficient_evidence": not paths,
        "prompt_hash": None,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "latency_sec": 0.0,
        "model": "deterministic-fallback",
        "fallback": True,
        "error": str(reason)[:500],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    records = []
    with args.inputs.open("r", encoding="utf-8") as handle:
        for line in handle:
            records.append(json.loads(line))
    if args.limit:
        records = records[:args.limit]
    if args.dry_run:
        if not records:
            print("No records")
            return
        print(format_prompt(records[0]))
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        with args.out.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    done.add(json.loads(line).get("record_key"))
                except json.JSONDecodeError:
                    pass
    pending = [record for record in records if record.get("record_key") not in done]
    print(f"pending={len(pending)} already_done={len(done)}", flush=True)

    lock = threading.Lock()
    sink = args.out.open("a", encoding="utf-8")

    def process(record):
        if not record.get("candidate_paths"):
            result = fallback_output(record, "empty candidate set")
        else:
            try:
                result = call_arbiter(record, args.base_url, args.model, args.api_key,
                                      args.timeout, args.temperature, args.max_tokens)
            except Exception as exc:  # noqa: BLE001
                result = fallback_output(record, exc)
        with lock:
            sink.write(json.dumps(result, ensure_ascii=False) + "\n")
            sink.flush()
        return result

    if args.workers <= 1:
        for index, record in enumerate(pending, start=1):
            process(record)
            if index % 20 == 0:
                print(f"processed {index}/{len(pending)}", flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process, record) for record in pending]
            for index, future in enumerate(concurrent.futures.as_completed(futures), start=1):
                future.result()
                if index % 20 == 0:
                    print(f"processed {index}/{len(pending)}", flush=True)
    sink.close()
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
