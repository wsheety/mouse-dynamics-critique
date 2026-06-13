# Intrusion Detection Using Mouse Dynamics - A Critical Reproduction Study

**Final Project - Data Science in Cyber (Dr. Uri Itai), University of Haifa**
**Author:** Waseem Sheety

A critical reproduction and evaluation of the paper **"Intrusion Detection Using
Mouse Dynamics"** (Antal & Egyed-Zsigmond, IET Biometrics, 2019), using the
**Balabit Mouse Dynamics Challenge** dataset. The project reproduces the
released pipeline, audits the methodology, rebuilds the full feature-extraction
pipeline from the raw logs (the part the released code omits), and re-runs the
official test-set task end-to-end against the public ground-truth labels.

## Source under review

- **Paper:** M. Antal, E. Egyed-Zsigmond, *Intrusion Detection Using Mouse Dynamics*, IET Biometrics 8(5), 285-294, 2019 - https://arxiv.org/abs/1810.04668
- **Original code repository:** https://github.com/margitantal68/mouse_dynamics_balabit_chaoshen_dfl
- **Dataset:** Balabit Mouse Dynamics Challenge - https://github.com/balabit/Mouse-Dynamics-Challenge

## Headline findings

| Experiment | Metric | Result |
|---|---|---|
| Reproduction of the released protocol (single action) | mean ROC-AUC | **0.83** (paper's CV figure: 0.876) |
| Reproduction (10-action window, training part) | mean ROC-AUC | **0.99** (paper's Scenario A reaches 1.0) |
| **Real task** - official 816 test sessions, end-to-end rebuild (RF) | ROC-AUC | **0.968** (paper reports 0.92) |
| Real task (RF, session level) | precision / recall / MCC | 0.92 / 0.92 / 0.84 |
| Base rate - session-level precision at 1% / 0.1% attack prevalence | precision | **≈ 0.11 / ≈ 0.01** |
| Open-world (unseen attackers) | mean ROC-AUC | 0.815 vs 0.835 closed-world |

**Conclusion.** The discriminative result is real - our independent end-to-end
rebuild even exceeds the paper's own test-set number (0.97 vs 0.92). The
critique is about framing and reproducibility: the eye-catching "AUC → 1.0"
belongs to a balanced, closed-world, training-part protocol built on
aggregated, autocorrelated action windows; part of the separability comes from
a recording artefact (two client-clock populations) rather than behaviour; no
prevalence-aware metric is reported anywhere, and at realistic attack rates
precision collapses. The released code, meanwhile, covers only the
training-part protocol, never sets its seed (`np.random.seed(0)` evaluates to
`None`), trains 10 trees while claiming 100, and its feature files turn out to
be built from an undocumented temporal resampling of the raw signal. Full
analysis is in [`report/report.docx`](report/).

## Repository structure

```
.
├── README.md
├── requirements.txt
├── report/
│   ├── report.docx                     # full written report (source)
│   └── report.pdf                      # full written report (submission copy)
├── notebook/
│   └── mouse_dynamics_critique.ipynb   # complete, executed analysis notebook
├── src/                                # reusable, documented modules
│   ├── config.py                       # paths, constants, 39-feature schema
│   ├── data_io.py                      # dataset / feature loaders
│   ├── features.py                     # raw-event segmentation + 39-feature extraction
│   ├── antal_protocol.py               # faithful reproduction of Antal's evaluation
│   ├── modeling.py                     # corrected, real-task and open-world experiments
│   ├── metrics.py                      # full prevalence-aware metric suite
│   └── plots.py                        # plotting helpers
├── data/
│   ├── public_labels.csv               # official test-session labels
│   ├── antal_features/                 # Antal's precomputed 39-feature CSVs
│   └── extracted/                      # our re-extracted features (gzipped cache)
├── results/
│   ├── figures/                        # generated figures
│   └── tables/                         # generated result tables (notebook cache)
└── scripts/
    ├── download_data.sh                # fetch the raw Balabit dataset
    └── extract_features.py             # rebuild the 39-feature tables from raw logs
```

## Setup

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

## How to run

The notebook is **self-contained**: it ships with Antal's precomputed features,
our gzipped re-extracted features, and the cached result tables, so it runs
end-to-end **without** downloading the 242 MB raw dataset.

```bash
jupyter notebook notebook/mouse_dynamics_critique.ipynb
# Run all cells (Kernel -> Restart & Run All)
```

To regenerate everything from the raw data instead of the cached features:

```bash
bash scripts/download_data.sh          # clones the raw Balabit dataset into data/raw/
python3 scripts/extract_features.py    # rebuilds data/extracted/*.csv.gz from the raw logs
# then delete results/tables/*.csv and re-run the notebook
```

## Dataset source

The raw data is the **Balabit Mouse Dynamics Challenge** set
(Fülöp, Kovács, Kurics, Windhager-Pokol, 2016), released at
https://github.com/balabit/Mouse-Dynamics-Challenge. It contains raw mouse
event logs for 10 remote-desktop users (timestamps, button, state, screen
coordinates), split into legitimate training sessions and partially-labelled
test sessions. The "illegal" test sessions are simulated by mixing other users'
sessions into a victim's test folder.

## Reproducibility notes

- All experiments use a single fixed seed (`config.RANDOM_STATE = 42`).
- The notebook caches deterministic results under `results/tables/`; delete that
  folder to force a clean recomputation.
- `src/features.py` follows every extraction rule the paper documents (10 s
  segmentation gap, ≥ 4 events per action, scroll exclusion, the exact series
  definitions) and states its choices explicitly where the paper is ambiguous;
  the notebook validates the extractor against Antal's published feature
  medians and the paper's action-composition table, and documents the one
  irreducible gap (the released features come from an undocumented temporal
  resampling of the raw signal).
