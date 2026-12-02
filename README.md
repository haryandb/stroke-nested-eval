# Replication package — Strict evaluation of imbalanced stroke prediction models

Replication package for:

> Haryan Dwi Baharna, Ade Agung Kurniawan, and Hermanto,
> "Strict Evaluation of Imbalanced Stroke Prediction Models: Nested Cross-Validation, Probability Calibration, and F1-Based Threshold Analysis,"
> *Jurnal Online Informatika* (JOIN).

Everything a reader needs to re-run the experiments and to check every number
reported in the manuscript against a machine-readable metric file.

## Contents

| Path | Role |
| --- | --- |
| `common_eval.py` | Shared helpers: dataset specs, metrics, threshold selection, JSON merge |
| `baseline_leaky.py` | Deliberately leaky baseline + leakage ablation |
| `eval_improved.py` | Tuned models on the stroke and heart-failure datasets |
| `nested_eval.py` | Nested cross-validation, SMOTE ablation, multi-seed runs |
| `threshold_oof_eval.py` | Cross-fitted OOF thresholds, McNemar tests |
| `calibration_eval.py` | Sigmoid calibration, Brier score, ECE, paired bootstrap |
| `metrics.json` | Source of truth for baseline / improved / comparison numbers |
| `metrics_nested.json` | Source of truth for nested, ablation, and multi-seed numbers |
| `metrics_threshold_policy.json` | Source of truth for threshold and McNemar numbers |
| `metrics_calibration.json` | Source of truth for calibration numbers |
| `artifacts/preds_*.json` | Out-of-fold and holdout predictions used by downstream scripts |

The four `metrics_*.json` files are the exact files every figure and table in
the manuscript was verified against.

## Requirements

- Python 3.9.6
- Pinned dependencies (the versions used for all reported runs):

```bash
pip install -r requirements.txt
```

## Data (not redistributed here)

The datasets are **not** included, because their portal licences restrict
redistribution. Download them yourself and place them at the paths below.

**1. Stroke Prediction Dataset** → `data/stroke.csv`

- Portal: <https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset>
- Mirror: <https://raw.githubusercontent.com/farhanfdhll/healthcare-stroke-dataset/main/healthcare-dataset-stroke-data.csv>
- Expected file: **316,971 bytes**, MD5 **`3f25a4c2f2963d969e1a156c08968577`**
  (5,110 rows × 12 columns; 249 positive, 4.87%)
- Portal licence *"Data files © Original Authors"*: educational use only, and
  the original authors must be cited. Both conditions are satisfied by this
  work; verify the licence yourself before reuse.

**2. Heart Failure Clinical Records (UCI 519)** → `data/heart_failure.csv`

- Portal: <https://archive.ics.uci.edu/static/public/519/data.csv>
- Expected file: 299 rows, 96 positive (32.11%), 12,239 bytes

Quick check after downloading:

```bash
md5 -q data/stroke.csv   # 3f25a4c2f2963d969e1a156c08968577
```

## Reproducing the results

Run in this order from the repository root (each script writes its own output
and is `random_state=42` unless stated otherwise):

```bash
python3 baseline_leaky.py        # -> metrics.json ("baseline") + artifacts/preds_baseline_*.json
python3 eval_improved.py         # -> metrics.json ("improved", "comparison")
python3 nested_eval.py           # -> metrics_nested.json ("nested", "ablation_smote", "multiseed")
python3 threshold_oof_eval.py    # -> metrics_threshold_policy.json
python3 calibration_eval.py      # -> metrics_calibration.json
```

Sequential order matters: `eval_improved.py` requires the `baseline` key that
`baseline_leaky.py` wrote, and `threshold_oof_eval.py` / `calibration_eval.py`
read both `metrics.json` and `artifacts/preds_improved_stroke.json`.

Total wall time of the full nested + ablation + multi-seed chain is about
**100 s** on an Apple M1 with 8 GB RAM; the whole five-script run stays well
under 10 minutes.

## Mapping to the manuscript

| Manuscript element | Where to look |
| --- | --- |
| Table 3 — leaky baseline vs strict protocol | `metrics.json` → `baseline`, `comparison` |
| Table 4 — nested cross-validation per model | `metrics_nested.json` → `nested` |
| Table 5 — SMOTE ablation, multi-seed | `metrics_nested.json` → `ablation_smote`, `multiseed` |
| Table 6 — three operating points | `metrics_threshold_policy.json` |
| Table 7 — threshold policy summary | `metrics_threshold_policy.json` |
| Figure 1 — ROC and PR curves | `artifacts/preds_improved_stroke.json` |
| Figure 2 — calibration curves | `metrics_calibration.json` |
| Bootstrap intervals and McNemar tests | `metrics_threshold_policy.json`, `metrics_calibration.json` |

## Reproducibility notes

- Thresholds and hyperparameters are always chosen from the training-fold
  out-of-fold predictions, never from the outer test fold; this is the main
  methodological point of the manuscript and is encoded in the scripts.
- `metrics_*.json` files are merged, not overwritten: `baseline_leaky.py` and
  `eval_improved.py` write different keys of the same `metrics.json`.
- Re-running with the pinned dependencies reproduces the reported values to
  the displayed precision; small last-digit drift is possible across platforms.

## License

[MIT](LICENSE) — © 2026 Haryan Dwi Baharna, Ade Agung Kurniawan, and Hermanto.

The licence covers the source code, the metric files, and the prediction
artifacts in this repository. It does **not** cover the datasets: they are not
redistributed here and remain under their own portal licences (see
[`data/README.md`](data/README.md)).

## Contact

Haryan Dwi Baharna — haryandb@gmail.com
