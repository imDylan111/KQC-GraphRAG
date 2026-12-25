#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate KQC (M3) checkpoints under test-time missing modalities.

Conditions: full, drop_ehr, drop_mri, drop_bio, drop_kg.
Missing feature blocks are replaced by the training-set feature mean (the
neutral value in standardized space). Missing KG uses an all-padding mask.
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

DIMS = {
    "ADNI": {"ehr": 14, "img": 64, "bio": 39},
    "AIBL": {"ehr": 2, "img": 64, "bio": 5},
    "NACC": {"ehr": 53, "img": 64, "bio": 43},
}
MODEL_ARGS = {
    "ADNI": {"embed_dim": 128, "transe_embed_dim": 128},
    "AIBL": {"ehr_dim": 2, "img_dim": 64, "bio_dim": 5, "embed_dim": 128,
             "transe_embed_dim": 128, "max_seq_len": 16},
    "NACC": {"ehr_dim": 53, "img_dim": 64, "bio_dim": 43, "embed_dim": 128,
             "num_heads": 4, "transe_embed_dim": 128},
}
SCALE_FEATURES = {"ADNI": True, "AIBL": False, "NACC": True}
MAX_SEQ_LEN = {"ADNI": 35, "AIBL": 16, "NACC": 45}


def metrics(y_true, probabilities):
    y_pred = probabilities.argmax(axis=1)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "auc": roc_auc_score(y_true, probabilities, multi_class="ovr", average="macro"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True, choices=sorted(DIMS))
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    os.environ["CLINICALKG_PROJECT_ROOT"] = str(args.data_root)
    sys.path.insert(0, str(args.repo_root))

    from clinicalKG.run.common.experiment_split import split_cohort_arrays
    from clinicalKG.KAMT_DemRKG import ADNI_model, AIBL_model, NACC_model
    from train_kqc_demrkg import build_kg_sequence

    module = {"ADNI": ADNI_model, "AIBL": AIBL_model, "NACC": NACC_model}[args.cohort]
    data = np.load(args.features, allow_pickle=True)
    features = data["features"].astype(np.float32)
    labels = data["labels"].astype(np.int64)
    record_ids = data["record_ids"].astype(str)
    patient_ids = data["patient_ids"].astype(str)
    from clinicalKG.run.common.experiment_split import cohort_frame

    filenames = cohort_frame(args.cohort)["filename"].astype(str).to_numpy()
    kg_dir = args.data_root / args.cohort / "DementiaHKG"
    sequence, mask = build_kg_sequence(
        filenames, args.mapping,
        kg_dir / f"{args.cohort}-DementiaHKG-Entity2ID.json",
        kg_dir / f"{args.cohort}-DementiaHKG-Embeddings.npy",
        MAX_SEQ_LEN[args.cohort],
    )
    (_, val_idx, test_idx) = __import__(
        "clinicalKG.run.common.experiment_split", fromlist=["cohort_indices"]).cohort_indices(args.cohort, labels)
    (x_train, x_val, x_test,
     seq_train, seq_val, seq_test,
     mask_train, mask_val, mask_test,
     y_train, y_val, y_test) = split_cohort_arrays(
        args.cohort, labels, features, sequence, mask, labels)

    if SCALE_FEATURES[args.cohort]:
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        x_train = scaler.fit_transform(imputer.fit_transform(x_train))
        x_test = scaler.transform(imputer.transform(x_test))
    else:
        x_train = x_train.copy()
        x_test = x_test.copy()

    train_mean = x_train.mean(axis=0)
    dims = DIMS[args.cohort]
    slices = {
        "ehr": slice(0, dims["ehr"]),
        "mri": slice(dims["ehr"], dims["ehr"] + dims["img"]),
        "bio": slice(dims["ehr"] + dims["img"], dims["ehr"] + dims["img"] + dims["bio"]),
    }
    conditions = ["full", "drop_ehr", "drop_mri", "drop_bio", "drop_kg"]
    args.out.mkdir(parents=True, exist_ok=True)
    per_seed = []

    for checkpoint in sorted(args.checkpoint_dir.glob("*last_seed_*.pt")):
        seed = int(checkpoint.stem.split("_")[-1])
        model = module.KGMultiModalTransformer(**MODEL_ARGS[args.cohort]).to(args.device)
        state = torch.load(checkpoint, map_location="cpu")["model_state_dict"]
        model.load_state_dict(state)
        model.eval()
        for condition in conditions:
            x = x_test.copy()
            seq = seq_test.copy()
            m = mask_test.copy()
            if condition in ("drop_ehr", "drop_mri", "drop_bio"):
                key = {"drop_ehr": "ehr", "drop_mri": "mri", "drop_bio": "bio"}[condition]
                x[:, slices[key]] = train_mean[slices[key]]
            if condition == "drop_kg":
                seq = np.zeros_like(seq)
                m = np.ones_like(m, dtype=bool)
                m[:, 0] = False
            loader = DataLoader(
                TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(seq).float(),
                              torch.from_numpy(m).bool(), torch.from_numpy(y_test).long()),
                batch_size=32, shuffle=False)
            probs = []
            with torch.no_grad():
                for batch_x, batch_seq, batch_mask, _ in loader:
                    logits = model(batch_x.to(args.device), batch_seq.to(args.device),
                                   batch_mask.to(args.device))
                    probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            probs = np.concatenate(probs)
            per_seed.append({"cohort": args.cohort, "seed": seed, "condition": condition,
                             **metrics(y_test, probs)})

    frame = pd.DataFrame(per_seed)
    frame.to_csv(args.out / "missing_modality_per_seed.csv", index=False)
    summary = frame.groupby("condition")[["accuracy", "precision", "recall", "f1", "auc"]].agg(["mean", "std"])
    summary.to_csv(args.out / "missing_modality_summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
