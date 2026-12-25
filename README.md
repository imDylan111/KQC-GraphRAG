# KQC-GraphRAG

**Knowledge Quality Control and Gated GraphLLM Evidence for Multimodal Dementia Diagnosis**

This repository accompanies the KG2026B course project on knowledge-graph-enhanced
dementia diagnosis (AD / MCI / NC). It contains the code, prompts, aggregate
results, and figures for the final system:

> **M8 = frozen KQC (M3) + gated GraphLLM evidence head**

The central finding is that **knowledge quality control matters more than adding
more graph/LLM modules**. On AIBL, KQC removes label-level and constant nodes and
re-introduces patient-specific APOE/cognitive evidence, improving test macro-F1
from 0.656 to 0.761. The gated GraphLLM evidence head adds a significant F1 gain
on NACC, but is neutral on AIBL and not significant on ADNI. A relation-aware
R-GCN subgraph variant (M9) does not exceed KQC.

## Results (5-seed mean, test)

| Cohort | DemRKGL (M2) | PrimeKGL | KQC (M3) | M8 (final) |
|---|---:|---:|---:|---:|
| ADNI F1 | 0.760 | **0.772** | 0.760 | 0.750 |
| ADNI AUC | 0.915 | **0.916** | 0.914 | 0.914 |
| AIBL F1 | 0.656 | 0.663 | **0.761** | 0.761 |
| AIBL AUC | 0.895 | 0.898 | 0.931 | **0.933** |
| NACC F1 | 0.745 | 0.750 | 0.747 | **0.758** |
| NACC AUC | 0.914 | **0.918** | 0.915 | 0.916 |

Statistical summary (paired per-record bootstrap/permutation, 10,000 resamples):

- AIBL KQC (M3) vs DemRKGL (M2): F1 +0.105 (p = 0.014); AUC +0.035 (p = 0.081).
- AIBL 10-seed robustness: F1 +0.099 (p = 0.015); AUC +0.035 (p = 0.113).
- NACC M8 vs KQC: F1 +0.0115 (p = 0.0017); AUC +0.0015 (p = 0.100).
- NACC M8 vs M2: F1 +0.0138 (p = 0.0010); AUC +0.0024 (p = 0.035).
- AIBL M8 vs M3: F1 -0.0002 (p = 1.000); AUC +0.0026 (p = 0.930).
- ADNI M8 vs M3: F1 -0.0103 (p = 0.077); AUC -0.0004 (p = 0.894).

**Do not claim** overall SOTA: PrimeKGL is strongest on ADNI, KQC has a marginal
AIBL F1 lead, and M8 is strongest on AIBL AUC and NACC F1.

The full Chinese report draft is available as
[`docs/KQC-GraphRAG_report_zh.docx`](docs/KQC-GraphRAG_report_zh.docx) (and
[`docs/KQC-GraphRAG_report_zh.md`](docs/KQC-GraphRAG_report_zh.md)); the editable
architecture layout is
[`docs/KQC_GraphRAG_architecture.drawio`](docs/KQC_GraphRAG_architecture.drawio).
The `.drawio` file is a layout reference for the course task, which requires the
final architecture to be redrawn manually in Visio rather than submitted as an
AIGC-generated image.

## Framework overview

![KQC-GraphRAG framework](figures/KQC-GraphRAG.png)

The final system is **M8 = frozen KQC (M3) + gated GraphLLM evidence**. KQC
repairs patient-specific knowledge queries; the GraphLLM evidence head adds a
significant F1 gain on NACC but is neutral on AIBL and not significant on ADNI.
The editable layout is in
[`docs/KQC_GraphRAG_architecture.drawio`](docs/KQC_GraphRAG_architecture.drawio).

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── LICENSE
├── code/                  # KQC, GraphRAG/GraphLLM, training, evaluation, statistics
├── docs/                  # report draft and editable architecture diagram
├── figures/               # final main figure and key ablation figures (PNG/PDF)
├── results/               # aggregate 5-seed summaries only
├── prompts/               # system/user prompt templates for the LLM arbiter
└── data/README.md         # data access instructions (no patient data included)
```

## Method summary

1. **KQC (Knowledge Quality Control)**
   - remove label-level nodes (`Alzheimer disease`, `Dementia`);
   - remove constant/generic nodes;
   - add `APOE` only when `apoe >= 1`;
   - add `Cognitive impairment` only when `MMSE <= 24` or `CDR >= 0.5`.
2. **GraphRAG evidence**
   - retrieve 2-hop paths from KQC patient nodes;
   - exclude 1-hop paths; prioritize mechanistic relations;
   - send patient context + candidate paths to a local Qwen2.5-7B-Instruct-AWQ
     server; no labels or filenames in the prompt;
   - validate every returned `path_id`;
   - build a 9-d evidence vector.
3. **M3**: multimodal KQC backbone (MRI/EHR/BIO + KQC node sequence).
4. **M8**: freeze M3 and train a small gated evidence head on the 9-d vector.
   Epoch 0 is exactly M3; validation selects whether the evidence head is used.
5. **M9**: GraphRAG-Subgraph route A: KQC-seeded 2-hop subgraph + relation-aware
   R-GCN; it is a negative result on AIBL.

## Data availability

Patient-level data are **not included**. ADNI, AIBL, and NACC require registration
and data-use agreements:

- ADNI: https://adni.loni.usc.edu/
- AIBL: https://www.aibl.csiro.au/
- NACC: https://naccdata.org/

The knowledge graphs used in this project are derived from DementiaHKG/PrimeKG
and the DemRKGL/PrimeKGL baseline. See [`data/README.md`](data/README.md) for
links and expected file layout. The repository intentionally excludes MRI,
patient mappings, cached feature tensors, path files, and per-record predictions.

## Reproduction outline

The code expects the original cohort tables, MRI features, and DementiaHKG
assets in a local `data/KG4_data` directory, plus the `clinicalKG` model code from
the DemRKGL repository. No patient data are redistributed here. `evaluate_primekg_test.py`
also expects the PrimeKGL branch of the baseline for its model classes.

```bash
# 1) audit the original patient queries
python code/kg_quality_audit.py --data-root data/KG4_data --out audit

# 2) build KQC mappings
python code/build_kqc_mapping.py --data-root data/KG4_data --kg-root data/AD_KG/KG_graph/DemRKGL --out kqc_mappings

# 3) train KQC (M3) and evaluate
python code/train_kqc_demrkg.py --cohort AIBL \
  --repo-root /path/to/DemRKG-model-clinicalKG --data-root data/KG4_data \
  --features cache/features_AIBL.npz --mapping kqc_mappings/AIBL-KQC-Entities.json \
  --out runs/AIBL_m3 --seeds 11,23,37,51,67 --epochs 200 --device cuda

# 4) build GraphRAG inputs, run the LLM arbiter, and build evidence features
python code/build_arbiter_inputs.py --help
python code/run_arbiter.py --help
python code/build_evidence_features.py --help
python code/filter_paths_by_arbiter.py --help

# 5) train M8 (frozen M3 + gated evidence head)
python code/train_evidence_head.py --cohort AIBL \
  --repo-root /path/to/DemRKG-model-clinicalKG --data-root data/KG4_data \
  --features cache/features_AIBL.npz --mapping kqc_mappings/AIBL-KQC-Entities.json \
  --evidence evidence_AIBL.npz --checkpoint-dir runs/AIBL_m3 --out runs/AIBL_m8 --device cuda

# 6) paired statistics
python code/stats_paired.py --cohort AIBL --m2-dir runs/aibl_m2 --m3-dir runs/AIBL_m8 \
  --out runs/aibl_m2_m8_stats.csv --resamples 10000
```

## Key figures

- [`figures/final_main_results.pdf`](figures/final_main_results.pdf): final M2/PrimeKGL/M3/M8 comparison.
- [`figures/heatmap_kqc_by_class.pdf`](figures/heatmap_kqc_by_class.pdf): KQC node prevalence by AIBL class.
- [`figures/component_ablation.pdf`](figures/component_ablation.pdf): KQC reduce-only vs full.
- [`figures/missing_modality_heatmap.pdf`](figures/missing_modality_heatmap.pdf): missing EHR/MRI/BIO/KG.

## Limitations

- KQC is significant on AIBL but not on ADNI/NACC; AIBL coverage after KQC is 45.5%.
- AIBL AUC is a positive trend only; NACC M8-vs-M3 AUC is not significant.
- The current MRI branch uses random, frozen 3D CNN features; a pretrained medical
  encoder is future work.
- No external zero-shot transfer or causal claims are made.
- The provided baseline's "knowledge branch" is a TransE entity-sequence +
  attention model; it is not a standard Relational GCN.

## Citation

If you use this repository, please cite the course report and the baseline work:

```bibtex
@misc{kqc_graphrag_2026,
  title={KQC-GraphRAG: Knowledge Quality Control and Gated GraphLLM Evidence for Multimodal Dementia Diagnosis},
  author={...},
  year={2026},
  howpublished={GitHub repository}
}
```

## License

MIT License; see [`LICENSE`](LICENSE).
