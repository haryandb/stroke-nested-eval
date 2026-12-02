"""PROTOKOL EVALUASI PENINGKATAN — dibandingkan terhadap baseline_leaky.py.

Dijalankan dengan:  python3 eval_improved.py
Output: metrics.json (key "improved" dan "comparison") + artifacts/preds_improved_<dataset>.json

Perbaikan protokol (semua di dalam pipeline/fold — TANPA leakage):

1. Preprocessing (imputer median/mode, one-hot, scaler) berada di DALAM Pipeline,
   sehingga hanya di-fit pada data latih tiap fold.
2. Evaluasi: Stratified k-fold (stroke 10-fold; heart-failure 10-fold REPEATED 3x,
   shuffle + random_state=42), prediksi OOF per sampel.
3. Imbalance: class_weight='balanced' (LR/RF/SVM) dan scale_pos_weight yang
   dihitung dari data latih fold (XGBoost); varian SMOTE hanya di dalam fold
   training (imblearn Pipeline, hanya fit — tidak pernah menyentuh fold uji).
4. Tuning hyperparameter: RandomizedSearchCV (scoring ROC-AUC, cv stratified 5).
5. Kalibrasi probabilitas: CalibratedClassifierCV (sigmoid, cv internal 3) —
   kalibrator dilatih HANYA dengan data latih fold.
6. Pemilihan threshold pada prediksi OOF: maksimum F1 (utama) dan Youden's J.
7. Metrik lengkap: accuracy, balanced accuracy, precision, recall, F1,
   specificity, ROC-AUC, PR-AUC, MCC, confusion matrix (rata-rata fold),
   bootstrap 95% CI, uji McNemar vs baseline pada test set yang SAMA.
8. Perbandingan final (holdout): tuning ulang HANYA pada 80% data latih
   (tanpa bocor ke 20% test baseline), threshold dari OOF internal data latih →
   prediksi test → McNemar paired dengan baseline.

Catatan kejujuran: tuning untuk metrik OOF memakai seluruh data (non-nested,
praktik umum) sehingga metrik OOF sedikit optimis; angka holdout+McNemar adalah
pembanding utama karena di sana tuning & threshold hanya memakai data latih.
"""

from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_eval import (  # noqa: E402
    DATASETS,
    METRIC_KEYS,
    RANDOM_STATE,
    binary_metrics,
    bootstrap_ci,
    load_dataset,
    load_predictions,
    mcnemar_test,
    now_s,
    read_metrics_json,
    save_predictions,
    select_threshold,
    write_metrics_json,
)

try:  # SMOTE hanya di dalam fold training (imblearn Pipeline = sampler ikut fit)
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE

    HAS_IMBLEARN = True
except Exception:  # pragma: no cover
    ImbPipeline = Pipeline
    SMOTE = None
    HAS_IMBLEARN = False

warnings.filterwarnings("ignore")


class FoldBalancedXGBClassifier(XGBClassifier):
    """XGBoost dengan scale_pos_weight dihitung dari data latih fold yang
    sedang dilatih (rasio kelas tidak pernah diambil dari fold uji)."""

    def fit(self, X, y, **kwargs):
        y = np.asarray(y)
        n0 = float(np.sum(y == 0))
        n1 = float(np.sum(y == 1))
        self.set_params(scale_pos_weight=max(1.0, n0 / n1) if n1 else 1.0)
        return super().fit(X, y, **kwargs)


# ---------------------------------------------------------------------------
# Preprocessing & model (semuanya di dalam pipeline -> aman untuk fold/CV)
# ---------------------------------------------------------------------------
def build_preprocessor(num_cols, cat_cols):
    steps = [("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                ("scl", StandardScaler())]), num_cols)]
    if cat_cols:
        steps.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("ohe", OneHotEncoder(handle_unknown="ignore",
                                                              sparse_output=False))]),
                      cat_cols))
    # Catatan: scaler dipasang sebagai step terpisah di tiap model pipeline
    # (imblearn Pipeline melarang pipeline bersarang sebagai intermediate step).
    return ColumnTransformer(steps, remainder="drop")


def build_models(num_cols, cat_cols, n_rows=None):
    models = {}

    models["logistic_regression"] = {
        "pipeline": ImbPipeline([("prep", build_preprocessor(num_cols, cat_cols)),
                                 ("scl", StandardScaler()),  # skala seragam (di dalam fold)
                                 ("clf", LogisticRegression(max_iter=2000,
                                                            class_weight="balanced",
                                                            random_state=RANDOM_STATE))]),
        "dist": {"clf__C": loguniform(1e-2, 1e2)},
        "n_iter": 12,
    }
    models["random_forest"] = {
        "pipeline": ImbPipeline([("prep", build_preprocessor(num_cols, cat_cols)),
                                 ("scl", StandardScaler()),  # skala seragam (di dalam fold)
                                 ("clf", RandomForestClassifier(class_weight="balanced",
                                                                random_state=RANDOM_STATE,
                                                                n_jobs=1))]),
        "dist": {"clf__n_estimators": randint(200, 801),
                 "clf__max_depth": [None, 5, 10, 20, 30],
                 "clf__min_samples_leaf": [1, 2, 4],
                 "clf__max_features": ["sqrt", 0.5]},
        "n_iter": 12,
    }
    models["svm_rbf"] = {
        "pipeline": ImbPipeline([("prep", build_preprocessor(num_cols, cat_cols)),
                                 ("scl", StandardScaler()),  # skala seragam (di dalam fold)
                                 ("clf", SVC(kernel="rbf", class_weight="balanced"))]),
        "dist": {"clf__C": loguniform(1e-1, 1e2),
                 "clf__gamma": loguniform(1e-4, 1e-1)},
        "n_iter": 12,
    }
    models["xgboost"] = {
        "pipeline": ImbPipeline([("prep", build_preprocessor(num_cols, cat_cols)),
                                 ("scl", StandardScaler()),  # skala seragam (di dalam fold)
                                 ("clf", FoldBalancedXGBClassifier(
                                     objective="binary:logistic", eval_metric="logloss",
                                     tree_method="hist", random_state=RANDOM_STATE,
                                     n_jobs=1, verbosity=0))]),
        "dist": {"clf__n_estimators": randint(100, 601),
                 "clf__max_depth": randint(3, 9),
                 "clf__learning_rate": loguniform(1e-2, 3e-1),
                 "clf__subsample": [0.7, 0.85, 1.0],
                 "clf__colsample_bytree": [0.7, 0.85, 1.0],
                 "clf__min_child_weight": [1, 3, 5]},
        "n_iter": 12,
    }
    if HAS_IMBLEARN:
        # Varian SMOTE: tanpa class_weight, oversampling minoritas HANYA di fold train
        models["logistic_regression_smote"] = {
            "pipeline": ImbPipeline([("prep", build_preprocessor(num_cols, cat_cols)),
                                 ("scl", StandardScaler()),  # skala seragam (di dalam fold)
                                     ("smp", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
                                     ("clf", LogisticRegression(max_iter=2000,
                                                                random_state=RANDOM_STATE))]),
            "dist": {"clf__C": loguniform(1e-2, 1e2)},
            "n_iter": 12,
        }
    return models


# ---------------------------------------------------------------------------
# CV loop manual (mendukung repeated split: skor OOF = rata-rata per sampel)
# ---------------------------------------------------------------------------
def jsonable(params):
    """Konversi skalar numpy/scipy dari best_params ke tipe JSON aman."""
    out = {}
    for k, v in params.items():
        if isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = float(v)
        elif isinstance(v, (np.bool_,)):
            out[k] = bool(v)
        else:
            out[k] = v
    return out


def run_oof(estimator, X, y, outer_cv):
    splits = list(outer_cv.split(X, y))
    n = len(y)
    scores = np.zeros(n, dtype=float)
    counts = np.zeros(n, dtype=float)
    fold_records = []
    for tr, te in splits:
        est = clone(estimator)
        est.fit(X.iloc[tr], y.iloc[tr])
        p = est.predict_proba(X.iloc[te])[:, 1]
        scores[te] += p
        counts[te] += 1.0
        fold_records.append((te, y.iloc[te].to_numpy(), p))
    assert np.all(counts > 0), "ada sampel tanpa prediksi OOF"
    scores /= counts
    return scores, fold_records


def aggregate_folds(fold_records, threshold):
    ms = [binary_metrics(yt, p, threshold) for _, yt, p in fold_records]
    mean = {k: round(float(np.mean([m[k] for m in ms])), 6) for k in METRIC_KEYS}
    std = {k: round(float(np.std([m[k] for m in ms])), 6) for k in METRIC_KEYS}
    cm = np.mean(np.array([m["confusion_matrix"] for m in ms], dtype=float), axis=0)
    return {
        "n_folds": len(ms),
        "threshold": threshold,
        "mean": mean,
        "std": std,
        "confusion_matrix_mean": np.round(cm, 3).tolist(),
    }


def tune(pipeline, dist, n_iter, X, y, n_jobs=-1):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        pipeline, dist, n_iter=n_iter, cv=cv, scoring="roc_auc",
        random_state=RANDOM_STATE, n_jobs=n_jobs, refit=True, error_score="raise",
    )
    search.fit(X, y)
    return search


def run_dataset(key):
    X, y, cat_cols, num_cols = load_dataset(key)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    n = len(y)
    t_ds = now_s()

    if key == "stroke":
        outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
        outer_desc = "StratifiedKFold(n_splits=10, shuffle=True, random_state=42)"
    else:
        outer_cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3,
                                           random_state=RANDOM_STATE)
        outer_desc = "RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)"

    print(f"[improved:{key}] n={n}, pos={int(y.sum())} ({y.mean()*100:.2f}%), "
          f"outer={outer_desc}", flush=True)

    models = build_models(num_cols, cat_cols, n)
    results = {}
    for name, spec in models.items():
        t0 = now_s()
        search = tune(spec["pipeline"], spec["dist"], spec["n_iter"], X, y)
        best_est = search.best_estimator_

        # OOF + kalibrasi: CalibratedClassifierCV fit HANYA pada train fold
        calib = CalibratedClassifierCV(clone(best_est), method="sigmoid", cv=3)
        oof_scores, fold_records = run_oof(calib, X, y, outer_cv)

        t_f1, _ = select_threshold(y, oof_scores, mode="f1")
        t_youden, _ = select_threshold(y, oof_scores, mode="youden")
        m05 = binary_metrics(y, oof_scores, threshold=0.5)
        mf1 = binary_metrics(y, oof_scores, threshold=t_f1)
        mty = binary_metrics(y, oof_scores, threshold=t_youden)
        folds05 = aggregate_folds(fold_records, 0.5)
        folds_f1 = aggregate_folds(fold_records, t_f1)
        ci = bootstrap_ci(y, oof_scores, threshold=t_f1, n_boot=2000)

        results[name] = {
            "best_params": jsonable(search.best_params_),
            "tuning": {"method": "RandomizedSearchCV", "n_iter": spec["n_iter"],
                        "cv": "StratifiedKFold(5, shuffle, rs=42)", "scoring": "roc_auc",
                        "best_cv_roc_auc": round(float(search.best_score_), 6)},
            "threshold_opt_f1": t_f1,
            "threshold_opt_youden": t_youden,
            "oof_metrics_t05": m05,
            "oof_metrics_t_opt_f1": mf1,
            "oof_metrics_t_opt_youden": mty,
            "per_fold_t05": folds05,
            "per_fold_t_opt_f1": folds_f1,
            "bootstrap_ci_oof_t_opt_f1": ci,
            "runtime_seconds": round(now_s() - t0, 2),
        }
        print(f"  [{name}] OOF AUC={m05['roc_auc']:.4f} PR-AUC={m05['pr_auc']:.4f} "
              f"F1@0.5={m05['f1']:.4f} F1@{t_f1}={mf1['f1']:.4f} "
              f"({results[name]['runtime_seconds']}s)", flush=True)

    # --- Pemilihan model terbaik: OOF ROC-AUC tertinggi (tie-break PR-AUC)
    def sort_key(item):
        m = item[1]["oof_metrics_t05"]
        return (m["roc_auc"], m["pr_auc"])

    best_name, best = max(results.items(), key=sort_key)

    # --- Holdout: test set YANG SAMA dengan baseline (dari artifacts)
    base = load_predictions(f"baseline_{key}")
    test_idx = np.array(base["test_indices"], dtype=int)
    train_idx = np.setdiff1d(np.arange(n), test_idx)
    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

    # Tuning ULANG hanya pada 80% data latih (tanpa bocor ke test baseline)
    spec = None
    for name, s in build_models(num_cols, cat_cols, n).items():
        if name == best_name:
            spec = s
    search_tr = tune(spec["pipeline"], spec["dist"], spec["n_iter"], X_tr, y_tr)

    # Threshold dari OOF internal data latih (5-fold + kalibrasi)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    inner_est = CalibratedClassifierCV(clone(search_tr.best_estimator_),
                                        method="sigmoid", cv=3)
    inner_scores, _ = run_oof(inner_est, X_tr, y_tr, inner_cv)
    th_f1, _ = select_threshold(y_tr, inner_scores, mode="f1")
    th_youden, _ = select_threshold(y_tr, inner_scores, mode="youden")

    final_est = CalibratedClassifierCV(clone(search_tr.best_estimator_),
                                        method="sigmoid", cv=3)
    final_est.fit(X_tr, y_tr)
    te_prob = final_est.predict_proba(X_te)[:, 1]
    te_m05 = binary_metrics(y_te, te_prob, threshold=0.5)
    te_m_f1 = binary_metrics(y_te, te_prob, threshold=th_f1)
    te_m_ty = binary_metrics(y_te, te_prob, threshold=th_youden)
    te_ci_f1 = bootstrap_ci(y_te, te_prob, threshold=th_f1, n_boot=2000)
    te_ci_05 = bootstrap_ci(y_te, te_prob, threshold=0.5, n_boot=2000)

    save_predictions(
        f"improved_{key}",
        {
            "test_indices": [int(i) for i in test_idx],
            "y_true": [int(v) for v in y_te],
            "y_prob": [float(v) for v in te_prob],
            "y_pred_t05": [int(v) for v in (te_prob >= 0.5)],
            "y_pred_protocol": [int(v) for v in (te_prob >= th_f1)],
        },
    )

    # --- McNemar paired: baseline vs improved pada sampel test yang sama
    y_true_te = np.asarray(base["y_true"])
    mcn_protocol = mcnemar_test(y_true_te, np.asarray(base["y_pred"]),
                                (te_prob >= th_f1).astype(int))
    mcn_t05 = mcnemar_test(y_true_te, np.asarray(base["y_pred"]),
                           (te_prob >= 0.5).astype(int))

    holdout = {
        "note": "Test set identik dengan baseline (split 80/20 tanpa stratify, idx sama). "
                "Tuning + threshold hanya dari 80% data latih (tanpa leakage).",
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_test_positive": int(y_te.sum()),
        "threshold_protocol_f1_from_train_oof": th_f1,
        "threshold_youden_from_train_oof": th_youden,
        "metrics_test_t05": te_m05,
        "metrics_test_protocol": te_m_f1,
        "metrics_test_youden": te_m_ty,
        "bootstrap_ci_test_protocol": te_ci_f1,
        "bootstrap_ci_test_t05": te_ci_05,
        "mcnemar_vs_baseline_protocol_vs_t05": mcn_protocol,
        "mcnemar_vs_baseline_t05_vs_t05": mcn_t05,
    }

    return {
        "config": {
            "outer_cv": outer_desc,
            "inner_tuning_cv": "StratifiedKFold(5, shuffle, rs=42), scoring=roc_auc, "
                               "RandomizedSearchCV (non-nested untuk metrik OOF)",
            "preprocessing": "imputer(median/mode) + one-hot + scaler DALAM Pipeline (fit per fold)",
            "imbalance": "class_weight='balanced' (LR/RF/SVM), scale_pos_weight per fold "
                         "(XGBoost)" + (", + SMOTE in-fold (varian logistic_regression_smote)"
                                        if HAS_IMBLEARN else ""),
            "calibration": "CalibratedClassifierCV(method='sigmoid', cv=3) per fold",
            "threshold_selection": "argmax F1 dan argmax Youden's J pada skor OOF",
            "bootstrap": "2000 replicate, percentile 95%",
            "random_state": RANDOM_STATE,
            "n_samples": int(n),
            "n_positive": int(y.sum()),
            "positive_rate": round(float(y.mean()), 4),
        },
        "models": results,
        "best_model_by_oof_roc_auc": best_name,
        "holdout": holdout,
        "runtime_seconds": round(now_s() - t_ds, 2),
    }


def build_comparison(baseline, improved, key):
    """Perbandingan PER METRIK pada test set yang sama (baseline vs improved)."""
    b = baseline[key]["metrics_test_full"]
    imp = improved[key]["holdout"]
    i05, ipro = imp["metrics_test_t05"], imp["metrics_test_protocol"]
    rows = []
    for m in METRIC_KEYS:
        base_v, pro_v = b[m], ipro[m]
        delta = round(pro_v - base_v, 6)
        pct = round((pro_v - base_v) / base_v * 100.0, 3) if base_v else None
        rows.append({
            "metric": m,
            "baseline_test_t05": base_v,
            "improved_test_t05": i05[m],
            "improved_test_protocol_t": pro_v,
            "delta_protocol_vs_baseline": delta,
            "pct_change_protocol": pct,
        })
    return {
        "evaluation_set": "20% test split baseline yang SAMA (pasang-sampel)",
        "threshold_improved": ipro["threshold"],
        "rows": rows,
        "oof_vs_baseline": {
            "baseline_reported_accuracy_only": baseline[key]["reported_metric_by_protocol"]["accuracy"],
            "improved_best_oof_roc_auc": improved[key]["models"][
                improved[key]["best_model_by_oof_roc_auc"]]["oof_metrics_t05"]["roc_auc"],
            "improved_best_oof_pr_auc": improved[key]["models"][
                improved[key]["best_model_by_oof_roc_auc"]]["oof_metrics_t05"]["pr_auc"],
        },
        "mcnemar_protocol": imp["mcnemar_vs_baseline_protocol_vs_t05"],
        "mcnemar_t05": imp["mcnemar_vs_baseline_t05_vs_t05"],
        "bootstrap_ci_baseline_test": baseline[key]["bootstrap_ci_test"],
        "bootstrap_ci_improved_test_protocol": imp["bootstrap_ci_test_protocol"],
    }


def main():
    t_start = now_s()
    data = read_metrics_json()
    baseline = data.get("baseline")
    if not baseline:
        raise SystemExit("metrics.json belum punya key 'baseline' — jalankan baseline_leaky.py dulu.")

    improved, comparison = {}, {}
    for key in DATASETS:
        improved[key] = run_dataset(key)
        comparison[key] = build_comparison(baseline, improved, key)
        print(f"[improved:{key}] selesai {improved[key]['runtime_seconds']}s, "
              f"best={improved[key]['best_model_by_oof_roc_auc']}", flush=True)

    data["improved"] = improved
    data["comparison"] = comparison
    data["improved_runtime_seconds"] = round(now_s() - t_start, 2)
    write_metrics_json(data)
    print(f"[improved] selesai dalam {data['improved_runtime_seconds']}s -> metrics.json")


if __name__ == "__main__":
    main()
