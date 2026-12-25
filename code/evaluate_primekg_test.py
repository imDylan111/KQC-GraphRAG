#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate existing PrimeKGL checkpoints on the held-out test split.

Uses the same cached MRI/EHR/BIO features as the DemRKGL experiments, but builds
the PrimeKG patient sequence from the PrimeKG mapping and FullPrimeKG embeddings.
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
    parser.add_argument("--cohort", required=True, choices=sorted(MODEL_ARGS))
    parser.add_argument("--repo-root", required=True, type=Path, help="PrimeKGL branch repo root")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--embedding", required=True, type=Path)
    parser.add_argument("--entity2id", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    os.environ["CLINICALKG_PROJECT_ROOT"] = str(args.data_root)
    sys.path.insert(0, str(args.repo_root))

    from clinicalKG.run.common.experiment_split import split_cohort_arrays, cohort_frame
    from clinicalKG.PrimeKGL.ADNI import ADNI_model
    from clinicalKG.PrimeKGL.AIBL import AIBL_model
    from clinicalKG.PrimeKGL.NACC import NACC_model
    from train_kqc_demrkg import build_kg_sequence

    module = {"ADNI": ADNI_model, "AIBL": AIBL_model, "NACC": NACC_model}[args.cohort]
    data = np.load(args.features, allow_pickle=True)
    features = data["features"].astype(np.float32)
    labels = data["labels"].astype(np.int64)
    record_ids = data["record_ids"].astype(str)
    patient_ids = data["patient_ids"].astype(str)
    filenames = cohort_frame(args.cohort)["filename"].astype(str).to_numpy()
    sequence, mask = build_kg_sequence(
        filenames, args.mapping, args.entity2id, args.embedding, MAX_SEQ_LEN[args.cohort])
    (x_train, x_val, x_test,
     seq_train, seq_val, seq_test,
     mask_train, mask_val, mask_test,
     y_train, y_val, y_test) = split_cohort_arrays(
        args.cohort, labels, features, sequence, mask, labels)
    if SCALE_FEATURES[args.cohort]:
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        x_train = scaler.fit_transform(imputer.fit_transform(x_train))
        x_val = scaler.transform(imputer.transform(x_val))
        x_test = scaler.transform(imputer.transform(x_test))

    _, val_idx, test_idx = __import__(
        "clinicalKG.run.common.experiment_split", fromlist=["cohort_indices"]).cohort_indices(args.cohort, labels)
    args.out.mkdir(parents=True, exist_ok=True)

    for checkpoint in sorted(args.checkpoint_dir.glob(f"{args.cohort}_*PrimeKG*last_seed_*.pt")):
        seed = int(checkpoint.stem.split("_")[-1])
        model = module.KGMultiModalTransformer(**MODEL_ARGS[args.cohort]).to(args.device)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model_state_dict"])
        model.eval()
        results = {}
        for split_name, x, seq, m, y, idxs in [
            ("val", x_val, seq_val, mask_val, y_val, val_idx),
            ("test", x_test, seq_test, mask_test, y_test, test_idx),
        ]:
            loader = DataLoader(
                TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(seq).float(),
                              torch.from_numpy(m).bool(), torch.from_numpy(y).long()),
                batch_size=32, shuffle=False)
            probs = []
            with torch.no_grad():
                for bx, bs, bm, _ in loader:
                    logits = model(bx.to(args.device), bs.to(args.device), bm.to(args.device))
                    probs.append(torch.softmax(logits, 1).cpu().numpy())
            probs = np.concatenate(probs)
            results[split_name] = metrics(y, probs)
            if split_name == "test":
                pd.DataFrame({
                    "record_id": record_ids[idxs], "patient_id": patient_ids[idxs],
                    "y_true": y, "y_pred": probs.argmax(1),
                    "prob_0": probs[:, 0], "prob_1": probs[:, 1], "prob_2": probs[:, 2],
                }).to_csv(args.out / f"test_seed_{seed}.csv", index=False)
        print({k: {m: round(v, 4) for m, v in d.items()} for k, d in results.items()}, flush=True)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
