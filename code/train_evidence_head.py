#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
M8: frozen KQC (M3) + a small gated evidence head.

The backbone is an existing M3 checkpoint and is frozen. The LLM evidence
vector only adds a gated residual to the logits. Because the residual starts
at zero, epoch 0 is exactly M3; validation selects whether the evidence head is
worth using. This is a safe, auditable late-fusion test for Graph-LLM evidence.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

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


def logits_of(model, features, sequence, mask, device):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(features), 64):
            x = torch.from_numpy(features[start:start + 64]).float().to(device)
            seq = torch.from_numpy(sequence[start:start + 64]).float().to(device)
            m = torch.from_numpy(mask[start:start + 64]).bool().to(device)
            outputs.append(model(x, seq, m).cpu())
    return torch.cat(outputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True, choices=sorted(MODEL_ARGS))
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    os.environ["CLINICALKG_PROJECT_ROOT"] = str(args.data_root)
    sys.path.insert(0, str(args.repo_root))

    from clinicalKG.run.common.experiment_split import cohort_frame, split_cohort_arrays
    from clinicalKG.KAMT_DemRKG import ADNI_model, AIBL_model, NACC_model
    from train_kqc_demrkg import build_kg_sequence, metrics as train_metrics

    module = {"ADNI": ADNI_model, "AIBL": AIBL_model, "NACC": NACC_model}[args.cohort]
    data = np.load(args.features, allow_pickle=True)
    features = data["features"].astype(np.float32)
    labels = data["labels"].astype(np.int64)
    record_ids = data["record_ids"].astype(str)
    patient_ids = data["patient_ids"].astype(str)
    filenames = cohort_frame(args.cohort)["filename"].astype(str).to_numpy()
    kg_dir = args.data_root / args.cohort / "DementiaHKG"
    sequence, mask = build_kg_sequence(
        filenames, args.mapping,
        kg_dir / f"{args.cohort}-DementiaHKG-Entity2ID.json",
        kg_dir / f"{args.cohort}-DementiaHKG-Embeddings.npy",
        MAX_SEQ_LEN[args.cohort],
    )
    evidence_data = np.load(args.evidence, allow_pickle=False)
    evidence = evidence_data["features"].astype(np.float32)
    if not np.array_equal(evidence_data["filenames"].astype(str), filenames):
        raise ValueError("evidence feature order does not match cohort order")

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

    train_idx, val_idx, test_idx = __import__(
        "clinicalKG.run.common.experiment_split", fromlist=["cohort_indices"]).cohort_indices(args.cohort, labels)
    ev_train, ev_val, ev_test = evidence[train_idx], evidence[val_idx], evidence[test_idx]

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for checkpoint in sorted(args.checkpoint_dir.glob("*last_seed_*.pt")):
        seed = int(checkpoint.stem.split("_")[-1])
        model = module.KGMultiModalTransformer(**MODEL_ARGS[args.cohort]).to(args.device)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model_state_dict"])
        model.eval()
        base_train = logits_of(model, x_train, seq_train, mask_train, args.device)
        base_val = logits_of(model, x_val, seq_val, mask_val, args.device)
        base_test = logits_of(model, x_test, seq_test, mask_test, args.device)

        torch.manual_seed(seed)
        head = nn.Sequential(nn.Linear(evidence.shape[1], 16), nn.ReLU(), nn.Linear(16, 3))
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
        gate = nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.Adam(list(head.parameters()) + [gate], lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        train_ev = torch.from_numpy(ev_train).float()
        val_ev = torch.from_numpy(ev_val).float()
        test_ev = torch.from_numpy(ev_test).float()
        y_train_t = torch.from_numpy(y_train).long()
        base_val_probs = torch.softmax(base_val, 1).numpy()
        best = {
            "val_f1": train_metrics(y_val, base_val_probs)["f1"],
            "state": None, "epoch": 0, "val_logits": base_val, "test_logits": base_test,
        }
        for epoch in range(1, args.epochs + 1):
            head.train()
            optimizer.zero_grad()
            residual = gate * head(train_ev)
            loss = criterion(base_train + residual, y_train_t)
            loss.backward()
            optimizer.step()
            head.eval()
            with torch.no_grad():
                val_logits = base_val + gate * head(val_ev)
            val_probs = torch.softmax(val_logits, 1).numpy()
            val_f1 = train_metrics(y_val, val_probs)["f1"]
            if val_f1 > best["val_f1"]:
                best = {"val_f1": val_f1, "state": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                        "gate": float(gate.detach().cpu()), "epoch": epoch,
                        "val_logits": val_logits.detach().cpu(), "test_logits": None}
        if best["state"] is None or best["epoch"] == 0:
            best["test_logits"] = base_test
        else:
            head.load_state_dict(best["state"])
            gate.data.fill_(best["gate"])
            head.eval()
            with torch.no_grad():
                best["test_logits"] = base_test + gate * head(test_ev)
        test_probs = torch.softmax(best["test_logits"], 1).numpy()
        val_probs = torch.softmax(best["val_logits"], 1).numpy()
        rows.append({"seed": seed, "best_epoch": best["epoch"], "val_f1": best["val_f1"],
                     "test_f1": train_metrics(y_test, test_probs)["f1"],
                     "test_auc": train_metrics(y_test, test_probs)["auc"]})
        pd.DataFrame({
            "record_id": record_ids[test_idx], "patient_id": patient_ids[test_idx],
            "y_true": y_test, "y_pred": test_probs.argmax(1),
            "prob_0": test_probs[:, 0], "prob_1": test_probs[:, 1], "prob_2": test_probs[:, 2],
        }).to_csv(args.out / f"test_seed_{seed}.csv", index=False)
        print(rows[-1], flush=True)

    pd.DataFrame(rows).to_csv(args.out / "summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
