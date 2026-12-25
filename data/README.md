# Data access

No patient-level data are included in this repository. The experiments use:

- **ADNI** (Alzheimer's Disease Neuroimaging Initiative): https://adni.loni.usc.edu/
- **AIBL** (Australian Imaging, Biomarkers and Lifestyle Study): https://www.aibl.csiro.au/
- **NACC** (National Alzheimer's Coordinating Center): https://naccdata.org/

Each resource requires registration and has its own data-use agreement. The
repository does **not** redistribute MRI volumes, participant identifiers,
patient-to-KG mappings, paths, feature caches, or per-record predictions.

Knowledge-graph assets are derived from the public DemRKGL/PrimeKGL baseline and
PrimeKG/DementiaHKG releases. For the same experimental protocol, users should
obtain the baseline code and graph assets from:

- https://github.com/GoqiTea018/DemRKG-model
- https://github.com/mims-harvard/PrimeKG

Expected local layout for the training scripts:

```text
data/
├── KG4_data/
│   ├── ADNI/{AD.csv,mci.csv,normal.csv,DementiaHKG/}
│   ├── AIBL/{AD.csv,MCI.csv,NC.csv,DementiaHKG/}
│   └── NACC/{NACC_ad.csv,NACC_mci.csv,NACC_normal.csv,DementiaHKG/}
└── AD_KG/KG_graph/DemRKGL/
    └── {ADNI,AIBL,NACC}/DementiaHKG/
```
