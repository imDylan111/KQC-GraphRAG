#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Paired record-level bootstrap and permutation statistics for M2 vs M3.

Inputs are the per-seed test prediction files written by train_kqc_demrkg.py:
  runs/<cohort>_m2/test_seed_*.csv
  runs/<cohort>_m3/test_seed_*.csv

The test unit is the record. For each bootstrap resample, records are sampled
within each class (stratified) and the same resample is used for both methods
and for every seed. The statistic is the mean over seeds of the per-seed metric
difference. This preserves the paper's per-seed aggregation and pairing.
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score


def load_predictions(directory: Path):
    files = sorted(directory.glob("test_seed_*.csv"))
    if not files:
        raise FileNotFoundError(f"No test_seed_*.csv in {directory}")
    frames = []
    for path in files:
        frame = pd.read_csv(path)
        frame["seed"] = int(path.stem.split("_")[-1])
        frames.append(frame)
    merged = pd.concat(frames, ignore_index=True)
    return merged


def metric(y_true, probabilities, name):
    if name == "f1":
        return f1_score(y_true, probabilities.argmax(axis=1), average="macro", zero_division=0)
    if name == "auc":
        return roc_auc_score(y_true, probabilities, multi_class="ovr", average="macro")
    raise ValueError(name)


def stratified_indices(y_true, rng):
    indices = []
    for label in np.unique(y_true):
        group = np.flatnonzero(y_true == label)
        indices.append(rng.choice(group, size=len(group), replace=True))
    return np.concatenate(indices)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--m2-dir", required=True, type=Path)
    parser.add_argument("--m3-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--metrics", default="f1,auc")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    m2 = load_predictions(args.m2_dir)
    m3 = load_predictions(args.m3_dir)
    seeds = sorted(m2["seed"].unique())
    if seeds != sorted(m3["seed"].unique()):
        raise ValueError("M2 and M3 seed sets differ")

    # Align each seed's records by record_id.
    aligned = {}
    for seed in seeds:
        left = m2[m2["seed"] == seed].sort_values("record_id").reset_index(drop=True)
        right = m3[m3["seed"] == seed].sort_values("record_id").reset_index(drop=True)
        if not left["record_id"].equals(right["record_id"]):
            raise ValueError(f"record_id alignment failed for seed {seed}")
        if not left["y_true"].equals(right["y_true"]):
            raise ValueError(f"y_true alignment failed for seed {seed}")
        label = "y_true"
        prob_cols = [column for column in left.columns if column.startswith("prob_")]
        aligned[seed] = {
            "y": left[label].to_numpy(),
            "m2": left[prob_cols].to_numpy(),
            "m3": right[prob_cols].to_numpy(),
        }
    y = aligned[seeds[0]]["y"]
    if not all(np.array_equal(y, aligned[seed]["y"]) for seed in seeds):
        raise ValueError("test labels differ across seeds")

    rng = np.random.default_rng(args.seed)
    rows = []
    for metric_name in [item.strip() for item in args.metrics.split(",") if item.strip()]:
        observed_seed = []
        for seed in seeds:
            observed_seed.append(
                metric(aligned[seed]["y"], aligned[seed]["m3"], metric_name)
                - metric(aligned[seed]["y"], aligned[seed]["m2"], metric_name))
        observed = float(np.mean(observed_seed))

        bootstrap = []
        for _ in range(args.resamples):
            index = stratified_indices(y, rng)
            differences = []
            for seed in seeds:
                values = aligned[seed]
                differences.append(
                    metric(values["y"][index], values["m3"][index], metric_name)
                    - metric(values["y"][index], values["m2"][index], metric_name))
            bootstrap.append(np.mean(differences))
        bootstrap = np.asarray(bootstrap)

        permutation = np.empty(args.resamples)
        for index in range(args.resamples):
            swap = rng.random(len(y)) < 0.5
            differences = []
            for seed in seeds:
                values = aligned[seed]
                m2_probs = values["m2"].copy()
                m3_probs = values["m3"].copy()
                m2_swapped = np.where(swap[:, None], m3_probs, m2_probs)
                m3_swapped = np.where(swap[:, None], m2_probs, m3_probs)
                differences.append(
                    metric(values["y"], m3_swapped, metric_name)
                    - metric(values["y"], m2_swapped, metric_name))
            permutation[index] = np.mean(differences)
        p_value = (1 + np.sum(np.abs(permutation) >= abs(observed))) / (args.resamples + 1)

        rows.append({
            "cohort": args.cohort,
            "metric": metric_name,
            "m2_mean": float(np.mean([
                metric(aligned[seed]["y"], aligned[seed]["m2"], metric_name) for seed in seeds])),
            "m3_mean": float(np.mean([
                metric(aligned[seed]["y"], aligned[seed]["m3"], metric_name) for seed in seeds])),
            "difference_mean": observed,
            "bootstrap_ci_low": float(np.percentile(bootstrap, 2.5)),
            "bootstrap_ci_high": float(np.percentile(bootstrap, 97.5)),
            "p_value": float(p_value),
            "resamples": args.resamples,
            "seeds": ",".join(map(str, seeds)),
        })
        print(f"{args.cohort} {metric_name}: diff={observed:+.4f} "
              f"CI=[{rows[-1]['bootstrap_ci_low']:+.4f},{rows[-1]['bootstrap_ci_high']:+.4f}] "
              f"p={p_value:.4g}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
