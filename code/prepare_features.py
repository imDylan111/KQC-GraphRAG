#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Cache the exact raw multimodal features and pristine KG sequence used by the
DemRKGL notebooks, so that trained checkpoints can be re-evaluated on the held-out
test split without re-reading NIfTI volumes or re-building the KG sequence.

The feature construction mirrors:
  clinicalKG/KAMT_DemRKG/{cohort}三模态+DemRKG.ipynb
  - EHR / BIO column indices and replace rules are cohort-specific
  - MRI is a fixed 3D-CNN feature extractor seeded with 2026
  - label order is AD=2, MCI=1, NC=0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

COHORTS = {
    "ADNI": {
        "files": (("AD.csv", 2), ("mci.csv", 1), ("normal.csv", 0)),
        "mri_dirs": ("ad_nii_KG", "NC_nii_KG", "normal_nii_kg"),
        "ehr_cols": [2, 3, 4, 5, 6, 57, 58, 59, 60, 61, 62, 63, 64, 65],
        "bio_cols": [7, 20, 21, 22, 66, 67] + list(range(24, 57)),
        "replace": {"female": "0", "male": "1", "whi": "0", "blk": "1", "": "0", "ind": "3", "ans": "4"},
        "fill_nan_zero": False,
        "max_seq_len": 35,
        "feature_dims": (14, 64, 39),
        "batch_size": 16,
    },
    "AIBL": {
        "files": (("AD.csv", 2), ("MCI.csv", 1), ("NC.csv", 0)),
        "mri_dirs": ("AD", "MCI", "NC"),
        "ehr_cols": [3, 4],
        "bio_cols": [5, 18, 19, 20, 21],
        "replace": {"female": "0", "male": "1", "whi": "0", "blk": "1", "": "0", "no": "0",
                    "yes": "1", "ans": "2", "haw": "3", "ind": "4", "bl": "1"},
        "fill_nan_zero": False,
        "max_seq_len": 16,
        "feature_dims": (2, 64, 5),
        "batch_size": 16,
    },
    "NACC": {
        "files": (("NACC_ad.csv", 2), ("NACC_mci.csv", 1), ("NACC_normal.csv", 0)),
        "mri_dirs": ("NACC_nii_ad", "NACC_mci", "NACC_nii_no"),
        "ehr_cols": [3, 4, 5, 6, 7] + list(range(60, 108)),
        "bio_cols": [8] + list(range(18, 60)),
        "replace": {"female": "0", "male": "1", "whi": "0", "blk": "1", "": "0", "ind": "3",
                    "ans": "4", "no": "0", "yes": "1", "haw": "3"},
        "fill_nan_zero": True,
        "max_seq_len": 45,
        "feature_dims": (53, 64, 43),
        "batch_size": 4,
    },
}


class VolumeDataset(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        data = nib.load(path).get_fdata()
        start = [(axis - 64) // 2 for axis in data.shape]
        crop = data[start[0]:start[0] + 64, start[1]:start[1] + 64, start[2]:start[2] + 64]
        if crop.shape != (64, 64, 64):
            raise ValueError(f"Unexpected cropped shape {crop.shape} for {path}")
        return torch.from_numpy(crop.astype(np.float32)).unsqueeze(0)


def preprocess(values: pd.DataFrame, columns, replace: dict, fill_nan_zero: bool) -> np.ndarray:
    output = []
    for row in values.iloc[:, columns].itertuples(index=False, name=None):
        converted = []
        for item in row:
            if isinstance(item, str):
                item = replace.get(item, item)
            try:
                number = float(item)
                if np.isnan(number):
                    number = 0.0 if fill_nan_zero else np.nan
            except (TypeError, ValueError):
                number = 0.0 if fill_nan_zero else np.nan
            converted.append(number)
        output.append(converted)
    return np.asarray(output, dtype=np.float32)


def extract_mri_features(paths, model, device, batch_size, workers):
    loader = DataLoader(VolumeDataset(paths), batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=False)
    features = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            output = model(batch.to(device))
            features.append(output.detach().cpu().numpy())
    return np.concatenate(features, axis=0)


def build_kg_sequence(filenames, mapping_path, entity2id_path, embedding_path, max_seq_len):
    with open(mapping_path, "r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    with open(entity2id_path, "r", encoding="utf-8") as handle:
        entity2id = json.load(handle)
    embedding = torch.from_numpy(np.load(embedding_path)).float()
    embed_dim = embedding.shape[1]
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
                vectors.append(torch.zeros(embed_dim))
                mask.append(True)
        sequences.append(torch.stack(vectors))
        masks.append(torch.tensor(mask, dtype=torch.bool))
    sequence = torch.stack(sequences)
    mask = torch.stack(masks)
    all_padded = mask.all(dim=1)
    mask[all_padded, 0] = False
    return sequence.numpy(), mask.numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True, choices=sorted(COHORTS))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--repo-root", required=True, type=Path,
                        help="DemRKG-model-clinicalKG repo root (contains clinicalKG/)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--skip-mri", action="store_true")
    parser.add_argument("--reuse-mri", action="store_true",
                        help="Load <out>/mri_<cohort>.npy instead of re-extracting MRI features")
    parser.add_argument("--csv-limit", type=int, default=0, help="Debug only: truncate each class")
    args = parser.parse_args()

    config = COHORTS[args.cohort]
    os.environ["CLINICALKG_PROJECT_ROOT"] = str(args.data_root)
    os.environ.setdefault("CLINICALKG_SEED_COUNT", "5")
    os.environ.setdefault("KG_ABLATION_SEEDS", "11,23,37,51,67")
    sys.path.insert(0, str(args.repo_root))

    from clinicalKG.KAMT_DemRKG import ADNI_model, AIBL_model, NACC_model
    from clinicalKG.run.common.kg_ablation import sample_identity, seed_everything

    model_module = {"ADNI": ADNI_model, "AIBL": AIBL_model, "NACC": NACC_model}[args.cohort]
    dataset_dir = args.data_root / args.cohort
    frames = []
    features_parts = []
    mri_parts = []
    args.out.mkdir(parents=True, exist_ok=True)
    mri_cache_path = args.out / f"mri_{args.cohort}.npy"
    mri_cached = None
    if args.reuse_mri:
        if not mri_cache_path.is_file():
            raise FileNotFoundError(f"MRI cache not found: {mri_cache_path}")
        if args.csv_limit:
            raise ValueError("--reuse-mri cannot be combined with --csv-limit")
        mri_cached = np.load(mri_cache_path).astype(np.float32)
    mri_offset = 0

    seed_everything(2026)
    cnn = model_module.CNN_3D(num_class=64).to(args.device).eval()

    for (filename, _), mri_dir in zip(config["files"], config["mri_dirs"]):
        frame = pd.read_csv(dataset_dir / filename, keep_default_na=False)
        if args.csv_limit:
            frame = frame.iloc[:args.csv_limit].copy()
        frames.append(frame)
        paths = [dataset_dir / mri_dir / str(name) for name in frame["filename"].tolist()]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} MRI files missing, first={missing[0]}")
        if args.skip_mri:
            mri = np.zeros((len(frame), 64), dtype=np.float32)
        elif mri_cached is not None:
            mri = mri_cached[mri_offset:mri_offset + len(frame)]
            if len(mri) != len(frame):
                raise ValueError("MRI cache does not match the cohort row count")
            mri_offset += len(frame)
        else:
            mri = extract_mri_features(paths, cnn, args.device, config["batch_size"], args.num_workers)
        mri_parts.append(mri)
        ehr = preprocess(frame, config["ehr_cols"], config["replace"], config["fill_nan_zero"])
        bio = preprocess(frame, config["bio_cols"], config["replace"], config["fill_nan_zero"])
        features_parts.append(np.concatenate([ehr, mri, bio], axis=1))

    if not args.skip_mri and mri_cached is None:
        np.save(mri_cache_path, np.concatenate(mri_parts, axis=0).astype(np.float32))

    labels = np.concatenate([
        np.full(len(frame), label, dtype=np.int64)
        for (_, label), frame in zip(config["files"], frames)
    ])
    features = np.concatenate(features_parts, axis=0).astype(np.float32)
    filenames = np.asarray(
        np.concatenate([frame["filename"].astype(str).to_numpy() for frame in frames]), dtype=str)
    record_ids, patient_ids = sample_identity(frames, ["AD", "MCI", "NC"], dataset=args.cohort)

    expected_dims = sum(config["feature_dims"])
    if features.shape[1] != expected_dims:
        raise ValueError(f"feature width {features.shape[1]} != expected {expected_dims}")

    kg_dir = dataset_dir / "DementiaHKG"
    kg_seq, kg_mask = build_kg_sequence(
        filenames,
        kg_dir / f"{args.cohort}-DementiaHKG-Entities.json",
        kg_dir / f"{args.cohort}-DementiaHKG-Entity2ID.json",
        kg_dir / f"{args.cohort}-DementiaHKG-Embeddings.npy",
        config["max_seq_len"],
    )

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / f"features_{args.cohort}.npz",
        features=features,
        labels=labels,
        filenames=filenames,
        record_ids=record_ids,
        patient_ids=patient_ids,
        kg_seq=kg_seq,
        kg_mask=kg_mask,
    )
    metadata = {
        "cohort": args.cohort,
        "records": int(len(labels)),
        "feature_dims": config["feature_dims"],
        "ehr_bio_cols": {"ehr": config["ehr_cols"], "bio": config["bio_cols"]},
        "max_seq_len": config["max_seq_len"],
        "class_counts": {str(int(label)): int((labels == label).sum()) for label in sorted(set(labels))},
        "cnn_seed": 2026,
        "skip_mri": bool(args.skip_mri),
        "csv_limit": args.csv_limit,
    }
    (args.out / f"features_{args.cohort}.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"Saved {args.out / f'features_{args.cohort}.npz'}")


if __name__ == "__main__":
    main()
