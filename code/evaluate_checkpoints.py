#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate existing DemRKGL checkpoints on the held-out test split.

The checkpoints were trained on the train split and selected on validation.
This script does NOT retrain; it reuses cached raw features and the exact
DementiaHKG patient mapping used during training. It writes per-record test
predictions and per-seed summaries, and prints validation metrics so they can be
compared with the saved validation summary (feature-reproducibility check).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

MODEL_ARGS = {
    "ADNI": {"embed_dim": 128, "transe_embed_dim": 128},
    "AIBL": {"ehr_dim": 2, "img_dim": 64, "bio_dim": 5, "embed_dim": 128,
             "transe_embed_dim": 128, "max_seq_len": 16},
    "NACC": {"ehr_dim": 53, "img_dim": 64, "bio_dim": 43, "embed_dim": 128,
             "num_heads": 4, "transe_embed_dim": 128},
}
# The AIBL notebook uses raw features; ADNI and NACC use median imputation +
# standardization fit on the training split.
SCALE_FEATURES = {"ADNI": True, "AIBL": False, "NACC": True}


def metrics(y_true, probabilities):
    y_pred = probabilities.argmax(axis=1)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "auc": roc_auc_score(y_true, probabilities, multi_class="ovr", average="macro"),
    }


def predict(model, loader, device):
    model.eval()
    labels, probabilities = [], []
    with torch.no_grad():
        for features, sequence, mask, target in loader:
            logits = model(features.to(device), sequence.to(device), mask.to(device))
            labels.append(target.numpy())
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


def write_predictions(path, dataset, graph, seed, split, record_ids, patient_ids, labels, probabilities):
    rows = []
    for record_id, patient_id, label, probs in zip(record_ids, patient_ids, labels, probabilities):
        rows.append({
            "dataset": dataset,
            "graph": graph,
            "seed": seed,
            "evaluation_split": split,
            "record_id": record_id,
            "patient_id": patient_id,
            "y_true": int(label),
            "y_pred": int(np.argmax(probs)),
            **{f"prob_{index}": float(prob) for index, prob in enumerate(probs)},
        })
    pd.DataFrame(rows).to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True, choices=sorted(MODEL_ARGS))
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--graph", default="DementiaHKG")
    args = parser.parse_args()

    os.environ["CLINICALKG_PROJECT_ROOT"] = str(args.data_root)
    os.environ.setdefault("CLINICALKG_SEED_COUNT", "5")
    sys.path.insert(0, str(args.repo_root))

    from clinicalKG.run.common.experiment_split import cohort_indices, split_cohort_arrays
    from clinicalKG.KAMT_DemRKG import ADNI_model, AIBL_model, NACC_model

    module = {"ADNI": ADNI_model, "AIBL": AIBL_model, "NACC": NACC_model}[args.cohort]
    data = np.load(args.features, allow_pickle=False)
    features = data["features"].astype(np.float32)
    labels = data["labels"].astype(np.int64)
    record_ids = data["record_ids"].astype(str)
    patient_ids = data["patient_ids"].astype(str)
    sequence = data["kg_seq"].astype(np.float32)
    mask = data["kg_mask"].astype(bool)

    train_idx, val_idx, test_idx = cohort_indices(args.cohort, labels)
    (x_train, x_val, x_test,
     seq_train, seq_val, seq_test,
     mask_train, mask_val, mask_test,
     y_train, y_val, y_test) = split_cohort_arrays(
        args.cohort, labels, features, sequence, mask, labels)

    assert len(test_idx) == len(y_test) == x_test.shape[0]
    assert len(val_idx) == len(y_val) == x_val.shape[0]

    if SCALE_FEATURES[args.cohort]:
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        x_train = scaler.fit_transform(imputer.fit_transform(x_train))
        x_val = scaler.transform(imputer.transform(x_val))
        x_test = scaler.transform(imputer.transform(x_test))

    model = module.KGMultiModalTransformer(**MODEL_ARGS[args.cohort]).to(args.device)

    def loader(x, seq, m, y, batch_size=32):
        dataset = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(seq).float(),
                                torch.from_numpy(m).bool(), torch.from_numpy(y).long())
        return DataLoader(dataset, batch_size=batch_size, shuffle=False)

    args.out.mkdir(parents=True, exist_ok=True)
    val_rows, test_rows, prediction_frames = [], [], []
    for checkpoint in sorted(args.checkpoint_dir.glob("*last_seed_*.pt")):
        seed = int(checkpoint.stem.split("_")[-1])
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state["model_state_dict"])
        val_labels, val_probs = predict(model, loader(x_val, seq_val, mask_val, y_val), args.device)
        test_labels, test_probs = predict(model, loader(x_test, seq_test, mask_test, y_test), args.device)

        val_metrics = metrics(val_labels, val_probs)
        test_metrics = metrics(test_labels, test_probs)
        val_rows.append({"seed": seed, "split": "val", **val_metrics})
        test_rows.append({"seed": seed, "split": "test", **test_metrics})

        write_predictions(args.out / f"test_seed_{seed}.csv", args.cohort, args.graph, seed, "test",
                          record_ids[test_idx], patient_ids[test_idx], test_labels, test_probs)
        prediction_frames.append(pd.read_csv(args.out / f"test_seed_{seed}.csv"))
        print(f"{args.cohort} seed={seed} val_f1={val_metrics['f1']:.4f} "
              f"val_auc={val_metrics['auc']:.4f} | test_f1={test_metrics['f1']:.4f} "
              f"test_auc={test_metrics['auc']:.4f}")

    val_df = pd.DataFrame(val_rows)
    test_df = pd.DataFrame(test_rows)
    val_df.to_csv(args.out / "val_per_seed.csv", index=False)
    test_df.to_csv(args.out / "test_per_seed.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(args.out / "test_predictions.csv", index=False)

    existing = sorted(args.checkpoint_dir.glob("*summary.csv"))
    if existing:
        old = pd.read_csv(existing[0])
        merged = val_df.merge(old[["seed", "f1", "auc"]], on="seed", suffixes=("_ours", "_saved"))
        if len(merged):
            merged["f1_abs_diff"] = (merged["f1_ours"] - merged["f1_saved"]).abs()
            merged["auc_abs_diff"] = (merged["auc_ours"] - merged["auc_saved"]).abs()
            merged.to_csv(args.out / "val_reproducibility_check.csv", index=False)
            print("Validation reproducibility max |delta|:",
                  f"f1={merged['f1_abs_diff'].max():.6f}", f"auc={merged['auc_abs_diff'].max():.6f}")
            print(merged[["seed", "f1_ours", "f1_saved", "f1_abs_diff",
                          "auc_ours", "auc_saved", "auc_abs_diff"]].to_string(index=False))
        else:
            print("WARNING: no overlapping seed in saved summary")


if __name__ == "__main__":
    main()
