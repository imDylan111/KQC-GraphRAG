#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
M9: GraphRAG-Subgraph + relation-aware R-GCN.

Replace the KQC seed sequence with representations learned from each patient's
retrieved 2-hop subgraph. The final multimodal classifier is the same
KGMultiModalTransformer used in M2/M3, so the comparison isolates the graph
representation.
"""
from __future__ import annotations

import argparse
import copy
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
from torch.utils.data import DataLoader, Dataset

MODEL_ARGS = {
    "ADNI": {"embed_dim": 128, "transe_embed_dim": 128},
    "AIBL": {"ehr_dim": 2, "img_dim": 64, "bio_dim": 5, "embed_dim": 128,
             "transe_embed_dim": 128, "max_seq_len": 16},
    "NACC": {"ehr_dim": 53, "img_dim": 64, "bio_dim": 43, "embed_dim": 128,
             "num_heads": 4, "transe_embed_dim": 128},
}
MAX_SEQ_LEN = {"ADNI": 35, "AIBL": 16, "NACC": 45}
WEIGHT_DECAY = {"ADNI": 1e-4, "AIBL": 1e-3, "NACC": 1e-3}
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


class RGCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, num_relations):
        super().__init__()
        self.self_loop = nn.Linear(in_dim, out_dim)
        self.weight = nn.Parameter(torch.empty(num_relations, in_dim, out_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, node_features, adjacency):
        out = self.self_loop(node_features)
        # adjacency: [B, R, N, N], node_features: [B, N, D]
        messages = torch.einsum("brnm,bmi->brni", adjacency, node_features)
        out = out + torch.einsum("brni,rio->bno", messages, self.weight)
        return out


class SubgraphEncoder(nn.Module):
    def __init__(self, num_relations=18, hidden=128):
        super().__init__()
        self.input_norm = nn.LayerNorm(hidden)
        self.layer1 = RGCNLayer(hidden, hidden, num_relations)
        self.layer2 = RGCNLayer(hidden, hidden, num_relations)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(0.2)

    def forward(self, node_features, adjacency, seed_count, max_seq_len):
        h = self.input_norm(node_features)
        h = torch.relu(self.norm1(self.layer1(h, adjacency)))
        h = self.dropout(h)
        h = self.norm2(self.layer2(h, adjacency))
        batch, _, dim = h.shape
        sequence = torch.zeros(batch, max_seq_len, dim, device=h.device)
        mask = torch.ones(batch, max_seq_len, dtype=torch.bool, device=h.device)
        for i in range(batch):
            count = int(min(int(seed_count[i].item()), max_seq_len))
            if count > 0:
                sequence[i, :count] = h[i, :count]
                mask[i, :count] = False
            else:
                mask[i, 0] = False
        return sequence, mask


class SubgraphClassifier(nn.Module):
    def __init__(self, base_module, base_args, num_relations, max_seq_len):
        super().__init__()
        self.encoder = SubgraphEncoder(num_relations=num_relations)
        self.base = base_module.KGMultiModalTransformer(**base_args)
        self.max_seq_len = max_seq_len

    def forward(self, x, node_features, adjacency, seed_count, kqc_sequence=None, kqc_mask=None):
        sequence, mask = self.encoder(node_features, adjacency, seed_count, self.max_seq_len)
        if kqc_sequence is not None:
            sequence = sequence + kqc_sequence
            mask = mask & kqc_mask
            all_padded = mask.all(dim=1)
            mask[all_padded, 0] = False
        return self.base(x, sequence, mask)


class GraphDataset(Dataset):
    def __init__(self, features, labels, graphs, kqc_sequences=None, kqc_masks=None):
        self.features = features
        self.labels = labels
        self.graphs = graphs
        self.kqc_sequences = kqc_sequences
        self.kqc_masks = kqc_masks

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        graph = self.graphs[index]
        items = [torch.from_numpy(self.features[index]).float(),
                 torch.from_numpy(graph["node_features"]).float(),
                 torch.from_numpy(graph["adjacency"]).float(),
                 graph["seed_count"],
                 torch.tensor(int(self.labels[index]), dtype=torch.long)]
        if self.kqc_sequences is not None:
            items.append(torch.from_numpy(self.kqc_sequences[index]).float())
            items.append(torch.from_numpy(self.kqc_masks[index]).bool())
        return tuple(items)


def collate(batch):
    columns = list(zip(*batch))
    features, node_features, adjacency, seed_counts, labels = columns[:5]
    extra_columns = columns[5:]
    max_nodes = max(item.shape[0] for item in node_features)
    max_relations = adjacency[0].shape[0]
    node_batch = torch.zeros(len(batch), max_nodes, node_features[0].shape[1])
    adj_batch = torch.zeros(len(batch), max_relations, max_nodes, max_nodes)
    for i, (nodes, adj) in enumerate(zip(node_features, adjacency)):
        node_batch[i, :nodes.shape[0]] = nodes
        adj_batch[i, :, :nodes.shape[0], :nodes.shape[0]] = adj
    extra = ()
    if extra_columns:
        extra = (torch.stack(extra_columns[0]), torch.stack(extra_columns[1]).bool())
    return (torch.stack(features), node_batch, adj_batch,
            torch.tensor(seed_counts, dtype=torch.long), torch.stack(labels)) + extra


def make_graphs(subgraphs, filenames, embeddings):
    records = {record["filename"]: record for record in subgraphs["records"]}
    entity2id = subgraphs["entity2id"]
    relation2id = subgraphs["relation2id"]
    graphs = []
    for filename in filenames:
        record = records.get(str(filename), {"nodes": [], "edges": [], "seed_indices": []})
        nodes = record.get("nodes", [])
        n = max(1, len(nodes))
        node_features = np.zeros((n, embeddings.shape[1]), dtype=np.float32)
        for i, node in enumerate(nodes):
            if node in entity2id:
                node_features[i] = embeddings[entity2id[node]]
        adjacency = np.zeros((len(relation2id), n, n), dtype=np.float32)
        for head, tail, relation in record.get("edges", []):
            if relation in relation2id and head < n and tail < n:
                adjacency[relation2id[relation], head, tail] = 1.0
        graphs.append({"node_features": node_features, "adjacency": adjacency,
                       "seed_count": len(record.get("seed_indices", []))})
    return graphs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True, choices=sorted(MODEL_ARGS))
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--subgraphs", required=True, type=Path)
    parser.add_argument("--mapping", type=Path, default=None,
                        help="KQC mapping; enables the KQC residual")
    parser.add_argument("--kqc-residual", action="store_true",
                        help="add the original KQC seed sequence to the R-GCN sequence")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seeds", default="11,23,37,51,67")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--early-stop", action="store_true",
                        help="select the best validation-F1 checkpoint (validation only)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    os.environ["CLINICALKG_PROJECT_ROOT"] = str(args.data_root)
    sys.path.insert(0, str(args.repo_root))

    from clinicalKG.run.common.experiment_split import cohort_frame, cohort_indices
    from clinicalKG.run.common.kg_ablation import seed_everything
    from clinicalKG.KAMT_DemRKG import ADNI_model, AIBL_model, NACC_model
    from train_kqc_demrkg import build_kg_sequence

    module = {"ADNI": ADNI_model, "AIBL": AIBL_model, "NACC": NACC_model}[args.cohort]
    data = np.load(args.features, allow_pickle=True)
    features = data["features"].astype(np.float32)
    labels = data["labels"].astype(np.int64)
    record_ids = data["record_ids"].astype(str)
    patient_ids = data["patient_ids"].astype(str)
    filenames = cohort_frame(args.cohort)["filename"].astype(str).to_numpy()
    train_idx, val_idx, test_idx = cohort_indices(args.cohort, labels)
    subgraphs = torch.load(args.subgraphs, map_location="cpu")
    graphs = make_graphs(subgraphs, filenames, subgraphs["embeddings"])
    kqc_sequence = kqc_mask = None
    if args.kqc_residual:
        if args.mapping is None:
            raise ValueError("--mapping is required with --kqc-residual")
        kg_dir = args.data_root / args.cohort / "DementiaHKG"
        kqc_sequence, kqc_mask = build_kg_sequence(
            filenames, args.mapping,
            kg_dir / f"{args.cohort}-DementiaHKG-Entity2ID.json",
            kg_dir / f"{args.cohort}-DementiaHKG-Embeddings.npy",
            MAX_SEQ_LEN[args.cohort])

    # scale features on training split only
    if SCALE_FEATURES[args.cohort]:
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        train_x = scaler.fit_transform(imputer.fit_transform(features[train_idx]))
        val_x = scaler.transform(imputer.transform(features[val_idx]))
        test_x = scaler.transform(imputer.transform(features[test_idx]))
    else:
        train_x, val_x, test_x = features[train_idx], features[val_idx], features[test_idx]

    train_graphs = [graphs[i] for i in train_idx]
    val_graphs = [graphs[i] for i in val_idx]
    test_graphs = [graphs[i] for i in test_idx]
    train_ds = GraphDataset(train_x, labels[train_idx], train_graphs,
                            None if kqc_sequence is None else kqc_sequence[train_idx],
                            None if kqc_mask is None else kqc_mask[train_idx])
    val_ds = GraphDataset(val_x, labels[val_idx], val_graphs,
                          None if kqc_sequence is None else kqc_sequence[val_idx],
                          None if kqc_mask is None else kqc_mask[val_idx])
    test_ds = GraphDataset(test_x, labels[test_idx], test_graphs,
                           None if kqc_sequence is None else kqc_sequence[test_idx],
                           None if kqc_mask is None else kqc_mask[test_idx])
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    args.out.mkdir(parents=True, exist_ok=True)
    test_rows = []
    for seed in [int(item) for item in args.seeds.split(",") if item.strip()]:
        seed_everything(seed)
        generator = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  generator=generator, collate_fn=collate)
        model = SubgraphClassifier(module, MODEL_ARGS[args.cohort], len(subgraphs["relation2id"]),
                                   MAX_SEQ_LEN[args.cohort]).to(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate,
                                     weight_decay=WEIGHT_DECAY[args.cohort])
        criterion = nn.CrossEntropyLoss()
        y_val = labels[val_idx]
        best_val_f1 = -1.0
        best_state = None
        best_epoch = 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0
            for batch in train_loader:
                batch_x, nodes, adj, seed_count, batch_y = batch[:5]
                kqc_seq = batch[5].to(args.device) if len(batch) > 5 else None
                kqc_m = batch[6].to(args.device) if len(batch) > 5 else None
                batch_x = batch_x.to(args.device)
                nodes = nodes.to(args.device)
                adj = adj.to(args.device)
                seed_count = seed_count.to(args.device)
                batch_y = batch_y.to(args.device)
                optimizer.zero_grad()
                logits = model(batch_x, nodes, adj, seed_count, kqc_seq, kqc_m)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch_y)
            if args.early_stop or epoch % 20 == 0:
                model.eval()
                val_probs = predict(model, val_loader, args.device)
                val_metrics = metrics(y_val, val_probs)
                print(f"{args.cohort} seed={seed} epoch={epoch}/{args.epochs} "
                      f"loss={total_loss/len(train_ds):.4f} val_f1={val_metrics['f1']:.4f}",
                      flush=True)
                if args.early_stop and val_metrics["f1"] > best_val_f1:
                    best_val_f1 = val_metrics["f1"]
                    best_state = copy.deepcopy(model.state_dict())
                    best_epoch = epoch
        if args.early_stop and best_state is not None:
            model.load_state_dict(best_state)
            print(f"{args.cohort} seed={seed} selected epoch={best_epoch} "
                  f"val_f1={best_val_f1:.4f}", flush=True)
        model.eval()
        test_probs = predict(model, test_loader, args.device)
        test_metrics = metrics(labels[test_idx], test_probs)
        test_rows.append({"seed": seed, "split": "test", "best_epoch": best_epoch, **test_metrics})
        pd.DataFrame({
            "record_id": record_ids[test_idx], "patient_id": patient_ids[test_idx],
            "y_true": labels[test_idx], "y_pred": test_probs.argmax(1),
            "prob_0": test_probs[:, 0], "prob_1": test_probs[:, 1], "prob_2": test_probs[:, 2],
        }).to_csv(args.out / f"test_seed_{seed}.csv", index=False)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in test_rows[-1].items()}, flush=True)

    pd.DataFrame(test_rows).to_csv(args.out / "test_per_seed.csv", index=False)
    print("Saved", args.out)


def predict(model, loader, device):
    model.eval()
    outputs = []
    with torch.no_grad():
        for batch in loader:
            batch_x, nodes, adj, seed_count, _ = batch[:5]
            kqc_seq = batch[5].to(device) if len(batch) > 5 else None
            kqc_m = batch[6].to(device) if len(batch) > 5 else None
            logits = model(batch_x.to(device), nodes.to(device), adj.to(device),
                           seed_count.to(device), kqc_seq, kqc_m)
            outputs.append(torch.softmax(logits, 1).cpu().numpy())
    return np.concatenate(outputs)


if __name__ == "__main__":
    main()
