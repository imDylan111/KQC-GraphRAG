#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Train the DemRKGL classifier with a replaceable patient-to-KG mapping.

This is a thin, reproducible training loop around the same DemRKGL models and
the same cached MRI/EHR/BIO features used by the existing checkpoints. It can be
used both to reproduce the pristine baseline and to run the KQC mapping variant
(M3). Test predictions are saved separately; validation is never used to select
an epoch (final epoch, matching the original protocol).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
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
WEIGHT_DECAY = {"ADNI": 1e-4, "AIBL": 1e-3, "NACC": 1e-3}


def build_kg_sequence(filenames, mapping_path, entity2id_path, embedding_path, max_seq_len):
    with open(mapping_path, "r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    with open(entity2id_path, "r", encoding="utf-8") as handle:
        entity2id = json.load(handle)
    embedding = torch.from_numpy(np.load(embedding_path)).float()
    sequences, masks = [], []
    for filename in filenames:
        entry = mapping.get(str(filename).strip(), {})
        nodes = entry.get("input_nodes", []) if isinstance(entry, dict) else []
        vectors, mask = [], []
        for index in range(max_seq_len):
            if index < len(nodes) and nodes[index] != "[PAD]" and nodes[index] in entity2id:
                vectors.append(embedding[entity2id[nodes[index]]])
                mask.append(False)
            else:
                vectors.append(torch.zeros(embedding.shape[1]))
                mask.append(True)
        sequences.append(torch.stack(vectors))
        masks.append(torch.tensor(mask, dtype=torch.bool))
    sequence = torch.stack(sequences)
    mask = torch.stack(masks)
    all_padded = mask.all(dim=1)
    mask[all_padded, 0] = False
    return sequence.numpy(), mask.numpy()


def build_path_sequence(filenames, path_file, entity2id_path, embedding_path, max_seq_len, top_paths):
    """Encode the top retrieved path per patient as a path-vector sequence.

    Each path token is the mean of its node embeddings. This is the deterministic
    M4 path-evidence variant; the LLM arbiter can later replace the path list.
    """
    with open(entity2id_path, "r", encoding="utf-8") as handle:
        entity2id = json.load(handle)
    embedding = torch.from_numpy(np.load(embedding_path)).float()
    records = {}
    with open(path_file, "r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            records[str(record.get("filename"))] = record.get("paths", [])
    sequences, masks = [], []
    for filename in filenames:
        paths = sorted(records.get(str(filename), []), key=lambda item: -float(item.get("score", 0.0)))
        vectors, mask = [], []
        for path in paths[:top_paths]:
            nodes = [node for node in path.get("nodes", []) if node in entity2id]
            if not nodes:
                continue
            path_vector = torch.stack([embedding[entity2id[node]] for node in nodes]).mean(dim=0)
            if "weight" in path:
                path_vector = path_vector * float(path["weight"])
            vectors.append(path_vector)
            mask.append(False)
        for _ in range(max_seq_len - len(vectors)):
            vectors.append(torch.zeros(embedding.shape[1]))
            mask.append(True)
        sequences.append(torch.stack(vectors[:max_seq_len]))
        masks.append(torch.tensor(mask[:max_seq_len], dtype=torch.bool))
    sequence = torch.stack(sequences)
    mask = torch.stack(masks)
    all_padded = mask.all(dim=1)
    mask[all_padded, 0] = False
    return sequence.numpy(), mask.numpy()


def build_combined_sequence(filenames, mapping_path, path_file, entity2id_path,
                            embedding_path, max_seq_len, top_paths):
    """KQC patient seed nodes followed by LLM-selected path vectors."""
    with open(mapping_path, "r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    with open(entity2id_path, "r", encoding="utf-8") as handle:
        entity2id = json.load(handle)
    embedding = torch.from_numpy(np.load(embedding_path)).float()
    path_records = {}
    with open(path_file, "r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            path_records[str(record.get("filename"))] = record.get("paths", [])
    sequences, masks = [], []
    for filename in filenames:
        vectors = []
        entry = mapping.get(str(filename), {})
        for node in entry.get("input_nodes", []):
            if node != "[PAD]" and node in entity2id:
                vectors.append(embedding[entity2id[node]])
        paths = sorted(path_records.get(str(filename), []),
                       key=lambda item: (-float(item.get("weight", 1.0)), -float(item.get("score", 0.0))))
        for path in paths[:top_paths]:
            nodes = [node for node in path.get("nodes", []) if node in entity2id]
            if not nodes:
                continue
            path_vector = torch.stack([embedding[entity2id[node]] for node in nodes]).mean(dim=0)
            path_vector = path_vector * float(path.get("weight", 1.0))
            vectors.append(path_vector)
        vectors = vectors[:max_seq_len]
        mask = [False] * len(vectors)
        while len(vectors) < max_seq_len:
            vectors.append(torch.zeros(embedding.shape[1]))
            mask.append(True)
        sequences.append(torch.stack(vectors))
        masks.append(torch.tensor(mask, dtype=torch.bool))
    sequence = torch.stack(sequences)
    mask = torch.stack(masks)
    all_padded = mask.all(dim=1)
    mask[all_padded, 0] = False
    return sequence.numpy(), mask.numpy()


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
            "dataset": dataset, "graph": graph, "seed": seed, "evaluation_split": split,
            "record_id": record_id, "patient_id": patient_id,
            "y_true": int(label), "y_pred": int(np.argmax(probs)),
            **{f"prob_{index}": float(prob) for index, prob in enumerate(probs)},
        })
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True, choices=sorted(MODEL_ARGS))
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--kg-mode", choices=("mapping", "paths", "combined"), default="mapping")
    parser.add_argument("--path-file", type=Path, default=None,
                        help="JSONL from retrieve_paths.py; required for --kg-mode paths")
    parser.add_argument("--top-paths", type=int, default=20)
    parser.add_argument("--evidence-features", type=Path, default=None,
                        help="NPZ from build_evidence_features.py; appended to BIO features")
    parser.add_argument("--graph", default="DementiaHKG")
    parser.add_argument("--seeds", default="11,23,37,51,67")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    os.environ["CLINICALKG_PROJECT_ROOT"] = str(args.data_root)
    os.environ.setdefault("CLINICALKG_SEED_COUNT", "5")
    sys.path.insert(0, str(args.repo_root))

    from clinicalKG.run.common.experiment_split import cohort_indices, split_cohort_arrays
    from clinicalKG.run.common.kg_ablation import seed_everything
    from clinicalKG.KAMT_DemRKG import ADNI_model, AIBL_model, NACC_model

    module = {"ADNI": ADNI_model, "AIBL": AIBL_model, "NACC": NACC_model}[args.cohort]
    data = np.load(args.features, allow_pickle=True)
    features = data["features"].astype(np.float32)
    labels = data["labels"].astype(np.int64)
    record_ids = data["record_ids"].astype(str)
    patient_ids = data["patient_ids"].astype(str)
    from clinicalKG.run.common.experiment_split import cohort_frame

    filenames = cohort_frame(args.cohort)["filename"].astype(str).to_numpy()

    evidence_dim = 0
    if args.evidence_features is not None:
        evidence = np.load(args.evidence_features, allow_pickle=False)
        evidence_features = evidence["features"].astype(np.float32)
        evidence_filenames = evidence["filenames"].astype(str)
        if len(evidence_features) != len(features) or not np.array_equal(evidence_filenames, filenames):
            raise ValueError("evidence feature order/length does not match the cohort")
        features = np.concatenate([features, evidence_features], axis=1)
        evidence_dim = evidence_features.shape[1]

    kg_dir = args.data_root / args.cohort / "DementiaHKG"
    entity2id_path = kg_dir / f"{args.cohort}-DementiaHKG-Entity2ID.json"
    embedding_path = kg_dir / f"{args.cohort}-DementiaHKG-Embeddings.npy"
    if args.kg_mode == "paths":
        if args.path_file is None:
            raise ValueError("--path-file is required when --kg-mode paths")
        sequence, mask = build_path_sequence(
            filenames, args.path_file, entity2id_path, embedding_path,
            MAX_SEQ_LEN[args.cohort], args.top_paths)
    elif args.kg_mode == "combined":
        if args.path_file is None:
            raise ValueError("--path-file is required when --kg-mode combined")
        sequence, mask = build_combined_sequence(
            filenames, args.mapping, args.path_file, entity2id_path, embedding_path,
            MAX_SEQ_LEN[args.cohort], args.top_paths)
    else:
        sequence, mask = build_kg_sequence(
            filenames, args.mapping, entity2id_path, embedding_path,
            MAX_SEQ_LEN[args.cohort])

    (_, val_idx, test_idx) = cohort_indices(args.cohort, labels)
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

    def make_loader(x, seq, m, y, shuffle=False, generator=None):
        dataset = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(seq).float(),
                                torch.from_numpy(m).bool(), torch.from_numpy(y).long())
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, generator=generator)

    args.out.mkdir(parents=True, exist_ok=True)
    model_args = dict(MODEL_ARGS[args.cohort])
    if evidence_dim:
        base_bio = {"ADNI": 39, "AIBL": 5, "NACC": 43}[args.cohort]
        model_args["bio_dim"] = base_bio + evidence_dim

    seed_rows, val_rows, test_rows = [], [], []
    for seed in [int(item) for item in args.seeds.split(",") if item.strip()]:
        seed_everything(seed)
        generator = torch.Generator().manual_seed(seed)
        train_loader = make_loader(x_train, seq_train, mask_train, y_train, shuffle=True, generator=generator)
        val_loader = make_loader(x_val, seq_val, mask_val, y_val)
        test_loader = make_loader(x_test, seq_test, mask_test, y_test)

        model = module.KGMultiModalTransformer(**model_args).to(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate,
                                     weight_decay=WEIGHT_DECAY[args.cohort])
        criterion = torch.nn.CrossEntropyLoss()

        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0
            for batch_x, batch_seq, batch_mask, batch_y in train_loader:
                batch_x = batch_x.to(args.device)
                batch_seq = batch_seq.to(args.device)
                batch_mask = batch_mask.to(args.device)
                batch_y = batch_y.to(args.device).long()
                optimizer.zero_grad()
                logits = model(batch_x, batch_seq, batch_mask)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
            if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs:
                print(f"{args.cohort} seed={seed} epoch={epoch}/{args.epochs} "
                      f"train_loss={total_loss / max(len(train_loader), 1):.4f}", flush=True)

        torch.save({
            "dataset": args.cohort, "graph": args.graph, "seed": seed, "epoch": args.epochs,
            "model_selection": "final_epoch", "mapping": str(args.mapping),
            "kg_mode": args.kg_mode, "path_file": str(args.path_file) if args.path_file else None,
            "evidence_features": str(args.evidence_features) if args.evidence_features else None,
            "model_state_dict": model.state_dict(),
        }, args.out / f"last_seed_{seed}.pt")

        val_labels, val_probs = predict(model, val_loader, args.device)
        test_labels, test_probs = predict(model, test_loader, args.device)
        val_metric = metrics(val_labels, val_probs)
        test_metric = metrics(test_labels, test_probs)
        val_rows.append({"seed": seed, "split": "val", **val_metric})
        test_rows.append({"seed": seed, "split": "test", **test_metric})
        write_predictions(args.out / f"val_seed_{seed}.csv", args.cohort, args.graph, seed, "val",
                          record_ids[val_idx], patient_ids[val_idx], val_labels, val_probs)
        write_predictions(args.out / f"test_seed_{seed}.csv", args.cohort, args.graph, seed, "test",
                          record_ids[test_idx], patient_ids[test_idx], test_labels, test_probs)
        print(f"{args.cohort} seed={seed} val_f1={val_metric['f1']:.4f} "
              f"val_auc={val_metric['auc']:.4f} | test_f1={test_metric['f1']:.4f} "
              f"test_auc={test_metric['auc']:.4f}", flush=True)

    def save_summary(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    save_summary(args.out / "val_per_seed.csv", val_rows)
    save_summary(args.out / "test_per_seed.csv", test_rows)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
