"""Utilitas evaluasi bersama untuk baseline_leaky.py dan eval_improved.py.

Modul ini dipakai KEDUA skrip agar definisi metrik, bootstrap CI, uji McNemar,
dan loader dataset identik — syarat perbandingan yang adil baseline vs protokol
peningkatan. Semua fungsi menghitung angka dari run aktual (bukan konstanta).

Konvensi repo: random_state=42 di semua komponen acak.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

ML_DIR = os.path.dirname(os.path.abspath(__file__))
RANDOM_STATE = 42
METRICS_JSON = os.path.join(ML_DIR, "metrics.json")
ARTIFACTS_DIR = os.path.join(ML_DIR, "artifacts")

# ---------------------------------------------------------------------------
# Spesifikasi dataset (sumber diverifikasi dengan curl -I / API, lihat
# LAPORAN_ML.md bagian (a) untuk bukti kode status)
# ---------------------------------------------------------------------------
DATASETS = {
    "stroke": {
        "csv": os.path.join(ML_DIR, "data", "stroke.csv"),
        "target": "stroke",
        "drop": ["id"],
        "description": "Stroke Prediction Dataset (Kaggle fedesoriano), mirror GitHub raw",
        "source_url": (
            "https://raw.githubusercontent.com/farhanfdhll/"
            "healthcare-stroke-dataset/main/healthcare-dataset-stroke-data.csv"
        ),
        "source_status": "HTTP 200, 316971 byte (== totalBytes Kaggle API)",
        "kaggle_page": "https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset",
        "kaggle_api": (
            "https://www.kaggle.com/api/v1/datasets/view/"
            "fedesoriano/stroke-prediction-dataset"
        ),
    },
    "heart_failure": {
        "csv": os.path.join(ML_DIR, "data", "heart_failure.csv"),
        "target": "death_event",
        "drop": [],
        "description": "UCI Heart Failure Clinical Records (299 pasien)",
        "source_url": "https://archive.ics.uci.edu/static/public/519/data.csv",
        "source_status": "HTTP 200, 12239 byte (data_url resmi dari API UCI /api/dataset?id=519)",
        "kaggle_page": "",
        "kaggle_api": "",
    },
}


def load_dataset(key: str):
    """Muat dataset -> (X DataFrame, y Series, cat_cols, num_cols).

    Kolom pada DATASETS[key]['drop'] (mis. 'id' stroke) dibuang: kolom ID bukan
    fitur prediktif dan hanya menambah noise.
    """
    spec = DATASETS[key]
    df = pd.read_csv(spec["csv"])
    y = df[spec["target"]].astype(int)
    X = df.drop(columns=[spec["target"]] + spec["drop"])
    cat_cols = list(X.select_dtypes(include=["object", "category"]).columns)
    num_cols = [c for c in X.columns if c not in cat_cols]
    return X, y, cat_cols, num_cols


# ---------------------------------------------------------------------------
# Metrik
# ---------------------------------------------------------------------------
def binary_metrics(y_true, y_score, threshold=0.5):
    """Metrik evaluasi lengkap klasifikasi biner.

    y_score = probabilitas/keluaran skor mentah; label keputusan = (y_score >= threshold).
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    return {
        "threshold": round(float(threshold), 4),
        "n": int(len(y_true)),
        "positives_true": int(y_true.sum()),
        "positives_predicted": int(y_pred.sum()),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "specificity": round(float(spec), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 6),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 6),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 6),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


METRIC_KEYS = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "specificity",
    "roc_auc",
    "pr_auc",
    "mcc",
]


def bootstrap_ci(y_true, y_score, threshold=0.5, n_boot=2000, seed=RANDOM_STATE,
                 metric_keys=None):
    """Bootstrap nonparametrik 95% CI (percentile) untuk metrik utama.

    Resample baris dengan penggantian; metrik yang butuh dua kelas (roc_auc,
    pr_auc, mcc, dst.) dilewati bila satu replicate hanya berisi satu kelas.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    keys = metric_keys or ["accuracy", "balanced_accuracy", "f1", "roc_auc", "pr_auc", "mcc"]
    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp, ys = y_true[idx], y_pred[idx], y_score[idx]
        if len(np.unique(yt)) < 2:
            continue
        samples["accuracy"].append(accuracy_score(yt, yp))
        samples["balanced_accuracy"].append(balanced_accuracy_score(yt, yp))
        samples["f1"].append(f1_score(yt, yp, zero_division=0))
        samples["roc_auc"].append(roc_auc_score(yt, ys))
        samples["pr_auc"].append(average_precision_score(yt, ys))
        samples["mcc"].append(matthews_corrcoef(yt, yp))
    out = {}
    for k in keys:
        arr = np.asarray(samples[k], dtype=float)
        if arr.size == 0:
            out[k] = {"lo": None, "hi": None, "n_valid": 0}
            continue
        lo, hi = np.percentile(arr, [2.5, 97.5])
        out[k] = {
            "lo": round(float(lo), 6),
            "hi": round(float(hi), 6),
            "n_valid": int(arr.size),
            "n_boot": int(n_boot),
        }
    return out


def select_threshold(y_true, y_score, mode="f1"):
    """Pemilihan threshold pada prediksi OOF.

    mode='f1'      -> threshold yang memaksimalkan F1
    mode='youden'  -> threshold yang memaksimalkan Youden's J (recall + specificity - 1)
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    grid = np.linspace(0.005, 0.995, 199)
    best_t, best_v = 0.5, -1.0
    for t in grid:
        yp = (y_score >= t).astype(int)
        if mode == "f1":
            v = f1_score(y_true, yp, zero_division=0)
        else:  # youden
            tn, fp, fn, tp = confusion_matrix(y_true, yp, labels=[0, 1]).ravel()
            sens = tp / (tp + fn) if (tp + fn) else 0.0
            spec = tn / (tn + fp) if (tn + fp) else 0.0
            v = sens + spec - 1.0
        if v > best_v:
            best_v, best_t = v, float(t)
    return round(best_t, 4), round(float(best_v), 6)


def mcnemar_test(y_true, pred_a, pred_b):
    """Uji McNemar baseline (A) vs protokol peningkatan (B) pada sampel yang sama.

    b = A benar & B salah, c = A salah & B benar.
    Menghitung: (1) exact binomial dua sisi (scipy.stats.binomtest, fallback
    kombinatorik manual), (2) chi-square tanpa koreksi, (3) chi-square dengan
    koreksi kontinuitas (Yates).
    """
    y_true = np.asarray(y_true).astype(int)
    a = np.asarray(pred_a).astype(int)
    b = np.asarray(pred_b).astype(int)
    a_ok, b_ok = (a == y_true), (b == y_true)
    bcell = int(np.sum(a_ok & ~b_ok))  # baseline benar, improved salah
    ccell = int(np.sum(~a_ok & b_ok))  # baseline salah, improved benar
    n = bcell + ccell
    if n == 0:
        p_exact = p_chi2 = p_yates = 1.0
        stat_chi2 = stat_yates = 0.0
    else:
        try:
            from scipy.stats import binomtest, chi2

            p_exact = float(binomtest(bcell, n, 0.5).pvalue)
            stat_chi2 = (bcell - ccell) ** 2 / n
            p_chi2 = float(chi2.sf(stat_chi2, 1))
            stat_yates = (max(abs(bcell - ccell) - 1, 0.0) ** 2) / n
            p_yates = float(chi2.sf(stat_yates, 1))
        except Exception:  # pragma: no cover - fallback manual tanpa scipy
            from math import comb

            k = min(bcell, ccell)
            p_exact = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))
            stat_chi2 = (bcell - ccell) ** 2 / n
            p_chi2 = 1.0
            stat_yates = (max(abs(bcell - ccell) - 1, 0.0) ** 2) / n
            p_yates = 1.0
    return {
        "n_discordant": n,
        "b_baseline_better": bcell,  # baseline benar, improved salah
        "c_improved_better": ccell,  # baseline salah, improved benar
        "statistic_chi2": round(float(stat_chi2), 6),
        "p_chi2_uncorrected": round(float(p_chi2), 6),
        "statistic_yates": round(float(stat_yates), 6),
        "p_yates": round(float(p_yates), 6),
        "p_exact_binomial": round(float(p_exact), 6),
        "significant_at_05": bool(min(p_exact, p_yates) < 0.05),
    }


# ---------------------------------------------------------------------------
# metrics.json (merge, bukan timpa — baseline & improved ditulis skrip terpisah)
# ---------------------------------------------------------------------------
def read_metrics_json():
    if os.path.exists(METRICS_JSON):
        with open(METRICS_JSON, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def write_metrics_json(data):
    data["generated_at"] = datetime.now(timezone.utc).isoformat()
    with open(METRICS_JSON, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


def save_predictions(name, payload):
    """Simpan prediksi per sampel (untuk uji McNemar & bootstrap lintas skrip)."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    path = os.path.join(ARTIFACTS_DIR, f"preds_{name}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return path


def load_predictions(name):
    path = os.path.join(ARTIFACTS_DIR, f"preds_{name}.json")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def now_s():
    return time.time()
