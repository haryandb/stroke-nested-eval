"""EVALUASI KALIBRASI PROBABILITAS (temuan B2 review JOIN).

Dijalankan dengan:  python3 calibration_eval.py
Output: metrics_calibration.json

Mengukur apakah klaim "probability calibration" pada judul/naskah terbukti:
XGBoost dengan best_params TETAP dari metrics.json (improved.stroke.models.
xgboost.best_params — TIDAK ada tuning ulang) dibandingkan dalam dua varian:

  (a) raw       : probabilitas mentah XGBoost
  (b) calibrated: CalibratedClassifierCV(method='sigmoid', cv=3)

Protokol evaluasi (identik dengan eval_improved.py agar konsisten):
  - Split holdout: test_indices dari artifacts/preds_improved_stroke.json
    (split 80/20 baseline yang sama); train = indeks lainnya.
  - OOF: 5-fold StratifiedKFold(shuffle=True, random_state=42) pada 80% data
    latih → probabilitas OOF untuk kedua varian.
  - Threshold argmax-F1 dihitung dari OOF masing-masing varian (in-sample,
    dilabeli eksplisit) lalu dipakai pada OOF dan holdout.

Metrik per varian per set: Brier score, ECE 10 bin (equal-width, reliabilitas
|mean(y)-mean(p)| per bin), ROC-AUC, PR-AUC, F1@threshold-OOF, F1@0.5.
Selisih calibrated−raw diuji dengan bootstrap pasangan 2000 replicate (rs=42).
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_eval import (  # noqa: E402
    RANDOM_STATE,
    load_dataset,
    load_predictions,
    read_metrics_json,
    select_threshold,
)
from eval_improved import FoldBalancedXGBClassifier, build_preprocessor  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore")

ML_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(ML_DIR, "metrics_calibration.json")
N_ECE_BINS = 10
N_BOOT = 2000
DATASET_KEY = "stroke"


def ece_score(y_true, y_prob, n_bins=N_ECE_BINS):
    """Expected Calibration Error, 10 bin equal-width pada [0,1].

    ECE = sum_b (n_b / n) * |mean(y)_b - mean(p)_b| (versi reliabilitas).
    Bin kosong berkontribusi nol.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        nb = int(mask.sum())
        if nb == 0:
            continue
        ece += (nb / len(y)) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def calibration_metrics(y_true, y_prob, threshold):
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, dtype=float)
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "brier": round(float(brier_score_loss(y, p)), 6),
        "ece_10bin": round(ece_score(y, p, N_ECE_BINS), 6),
        "roc_auc": round(float(roc_auc_score(y, p)), 6),
        "pr_auc": round(float(average_precision_score(y, p)), 6),
        "threshold": round(float(threshold), 4),
        "f1_at_threshold": round(float(f1_score(y, (p >= threshold).astype(int),
                                                zero_division=0)), 6),
        "threshold_05": 0.5,
        "f1_at_0_5": round(float(f1_score(y, (p >= 0.5).astype(int),
                                         zero_division=0)), 6),
    }


def bootstrap_delta(y, p_raw, p_cal, metric, n_boot=N_BOOT, seed=RANDOM_STATE):
    """Bootstrap pasangan 95% CI untuk selisih (calibrated − raw).

    metric: 'brier' (per-sample loss) atau 'ece' (hitung ulang per replicate).
    """
    y = np.asarray(y).astype(int)
    p_raw = np.asarray(p_raw, dtype=float)
    p_cal = np.asarray(p_cal, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, size=n)
        if metric == "brier":
            d = (np.mean((y[i] - p_cal[i]) ** 2)
                 - np.mean((y[i] - p_raw[i]) ** 2))
        else:
            d = ece_score(y[i], p_cal[i]) - ece_score(y[i], p_raw[i])
        diffs.append(float(d))
    arr = np.asarray(diffs)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {
        "delta_point": round(float(
            (np.mean((y - p_cal) ** 2) - np.mean((y - p_raw) ** 2))
            if metric == "brier" else (ece_score(y, p_cal) - ece_score(y, p_raw))), 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "n_boot": int(n_boot),
        "significant_at_05": bool(lo > 0 or hi < 0),
    }


def build_xgb_pipeline(num_cols, cat_cols, best_params):
    """Pipeline XGBoost persis pola eval_improved.py + best_params dari metrics.json."""
    pipe = Pipeline([
        ("prep", build_preprocessor(num_cols, cat_cols)),
        ("scl", StandardScaler()),
        ("clf", FoldBalancedXGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", random_state=RANDOM_STATE,
            n_jobs=1, verbosity=0)),
    ])
    pipe.set_params(**best_params)
    return pipe


def oof_probs(estimator, X, y, n_splits=5):
    """OOF probabilitas; estimator di-clone & di-fit per fold train."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                         random_state=RANDOM_STATE)
    scores = np.zeros(len(y), dtype=float)
    for tr, te in cv.split(X, y):
        est = clone(estimator)
        est.fit(X.iloc[tr], y.iloc[tr])
        scores[te] = est.predict_proba(X.iloc[te])[:, 1]
    return scores


def run_variant(name, estimator_factory, X_tr, y_tr, X_te):
    """OOF (5-fold, data latih) + holdout (fit ulang pada seluruh data latih)."""
    est_oof = estimator_factory()
    oof_p = oof_probs(est_oof, X_tr, y_tr, n_splits=5)
    th, f1_oof = select_threshold(y_tr, oof_p, mode="f1")
    est_full = estimator_factory()
    est_full.fit(X_tr, y_tr)
    te_p = est_full.predict_proba(X_te)[:, 1]
    return {
        "variant": name,
        "threshold_argmax_f1_oof": th,
        "f1_oof_at_threshold_in_sample": f1_oof,
        "oof_probs": oof_p,
        "holdout_probs": te_p,
    }


def main():
    t0 = time.time()

    # --- best_params dari metrics.json (tanpa tuning ulang)
    mjson = read_metrics_json()
    best_params = mjson["improved"][DATASET_KEY]["models"]["xgboost"]["best_params"]

    # --- split identik baseline: test_indices dari artifacts
    preds = load_predictions(f"improved_{DATASET_KEY}")
    test_idx = np.array(preds["test_indices"], dtype=int)

    X, y, cat_cols, num_cols = load_dataset(DATASET_KEY)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    n = len(y)
    train_idx = np.setdiff1d(np.arange(n), test_idx)
    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

    def factory_raw():
        return build_xgb_pipeline(num_cols, cat_cols, best_params)

    def factory_cal():
        return CalibratedClassifierCV(
            build_xgb_pipeline(num_cols, cat_cols, best_params),
            method="sigmoid", cv=3)

    print(f"[calibration:{DATASET_KEY}] n={n}, train={len(train_idx)}, "
          f"test={len(test_idx)}, best_params={best_params}", flush=True)

    variants = {}
    for name, factory in [("raw", factory_raw), ("calibrated", factory_cal)]:
        vt0 = time.time()
        variants[name] = run_variant(name, factory, X_tr, y_tr, X_te)
        print(f"  [{name}] OOF Brier/AUC selesai "
              f"({round(time.time() - vt0, 1)}s)", flush=True)

    # --- Metrik per varian per set
    report_variants = {}
    for name in ("raw", "calibrated"):
        v = variants[name]
        th = v["threshold_argmax_f1_oof"]
        report_variants[name] = {
            "calibration": "tanpa kalibrasi (probabilitas mentah XGBoost)" if name == "raw"
                           else "CalibratedClassifierCV(method='sigmoid', cv=3)",
            "threshold_argmax_f1_oof": th,
            "oof": calibration_metrics(y_tr, v["oof_probs"], th),
            "holdout": calibration_metrics(y_te, v["holdout_probs"], th),
        }

    # --- Selisih calibrated − raw (+ CI bootstrap pasangan)
    diffs = {}
    for set_name, y_arr in [("oof", y_tr), ("holdout", y_te)]:
        p_raw = variants["raw"][f"{set_name}_probs"]
        p_cal = variants["calibrated"][f"{set_name}_probs"]
        m_raw = report_variants["raw"][set_name]
        m_cal = report_variants["calibrated"][set_name]
        diffs[set_name] = {
            "brier": dict(
                bootstrap_delta(y_arr, p_raw, p_cal, "brier"),
                delta_raw_to_cal=round(m_cal["brier"] - m_raw["brier"], 6)),
            "ece_10bin": dict(
                bootstrap_delta(y_arr, p_raw, p_cal, "ece"),
                delta_raw_to_cal=round(m_cal["ece_10bin"] - m_raw["ece_10bin"], 6)),
            "roc_auc_delta": round(m_cal["roc_auc"] - m_raw["roc_auc"], 6),
            "pr_auc_delta": round(m_cal["pr_auc"] - m_raw["pr_auc"], 6),
            "f1_at_threshold_delta": round(m_cal["f1_at_threshold"]
                                           - m_raw["f1_at_threshold"], 6),
            "f1_at_0_5_delta": round(m_cal["f1_at_0_5"] - m_raw["f1_at_0_5"], 6),
        }

    # --- Kesimpulan dari angka aktual (tanpa memaksa klaim)
    d_oof, d_ho = diffs["oof"], diffs["holdout"]
    lower_brier = (d_oof["brier"]["delta_raw_to_cal"] < 0
                   and d_ho["brier"]["delta_raw_to_cal"] < 0)
    lower_ece = (d_oof["ece_10bin"]["delta_raw_to_cal"] < 0
                 and d_ho["ece_10bin"]["delta_raw_to_cal"] < 0)
    sig_brier = (d_oof["brier"]["significant_at_05"]
                 and d_ho["brier"]["significant_at_05"])
    sig_ece = (d_oof["ece_10bin"]["significant_at_05"]
               and d_ho["ece_10bin"]["significant_at_05"])

    if lower_brier and lower_ece and (sig_brier or sig_ece):
        verdict = "terbukti"
    elif lower_brier and lower_ece:
        verdict = "arah mendukung, tetapi tidak signifikan"
    else:
        verdict = "tidak terbukti"

    conclusion = {
        "verdict": verdict,
        "brier_lower_both_sets": bool(lower_brier),
        "ece_lower_both_sets": bool(lower_ece),
        "brier_delta_significant_both_sets": bool(sig_brier),
        "ece_delta_significant_both_sets": bool(sig_ece),
        "text": (
            f"Selisih calibrated−raw Brier: OOF {d_oof['brier']['delta_raw_to_cal']:+.6f} "
            f"(95% CI {d_oof['brier']['ci95_lo']:+.6f}..{d_oof['brier']['ci95_hi']:+.6f}), "
            f"holdout {d_ho['brier']['delta_raw_to_cal']:+.6f} "
            f"(95% CI {d_ho['brier']['ci95_lo']:+.6f}..{d_ho['brier']['ci95_hi']:+.6f}); "
            f"ECE-10: OOF {d_oof['ece_10bin']['delta_raw_to_cal']:+.6f}, "
            f"holdout {d_ho['ece_10bin']['delta_raw_to_cal']:+.6f}. "
            f"Status klaim kalibrasi: {verdict}."
        ),
    }

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "dataset": DATASET_KEY,
            "model": "XGBoost (FoldBalancedXGBClassifier) — best_params dari "
                     "metrics.json improved.stroke.models.xgboost.best_params "
                     "(tanpa tuning ulang)",
            "best_params": best_params,
            "variants": ["raw", "calibrated"],
            "calibration": "CalibratedClassifierCV(method='sigmoid', cv=3)",
            "oof_cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42) "
                      "pada 80% data latih",
            "holdout": f"test_indices dari artifacts/preds_improved_{DATASET_KEY}.json "
                       "(split identik baseline), train = indeks lainnya",
            "threshold": "argmax F1 pada OOF varian masing-masing (in-sample), "
                         "juga dilaporkan F1 pada 0.5",
            "ece": f"{N_ECE_BINS} bin equal-width, |mean(y)-mean(p)| per bin",
            "bootstrap": f"{N_BOOT} replicate pasangan, percentile 95%, "
                         f"random_state={RANDOM_STATE}",
            "random_state": RANDOM_STATE,
            "n_samples": int(n),
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
        },
        "variants": report_variants,
        "differences_calibrated_minus_raw": diffs,
        "conclusion": conclusion,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(f"[calibration] selesai {out['runtime_seconds']}s -> {OUT_JSON}")
    print(f"[calibration] verdict: {verdict}")
    print(conclusion["text"])


if __name__ == "__main__":
    main()
