"""EVALUASI KETAT: Nested CV, ablasi SMOTE, dan multi-seed (dataset stroke).

Dijalankan dengan:  python3 nested_eval.py
Output: metrics_nested.json (key: "nested", "ablation_smote", "multiseed")

Tiga eksperimen (semua angka dihitung dari run aktual, seed mengikuti konvensi repo):

(a) NESTED CV stroke — outer StratifiedKFold(5); di tiap fold training:
    RandomizedSearchCV (inner StratifiedKFold(3), n_iter=6, scoring=roc_auc)
    untuk TIGA kandidat keluarga (LogisticRegression / RandomForest / XGBoost);
    keluarga dengan inner ROC-AUC terbaik dipilih per outer fold; kalibrasi
    sigmoid HANYA pada data training fold; threshold F1 dipilih dari prediksi
    OOF data training fold (bukan fold luar); fold luar dievaluasi.
    Metrik per keluarga + prosedur terpilih: mean±std, CM agregat, threshold/fold.

(b) ABLASI SMOTE stroke — 10-fold, SATU model (LogisticRegression), 3 kondisi:
    (i)   SMOTE global + preprocessing global SEBELUM fold (leakage gaya
          literatur: tetangga minoritas diambil dari SELURUH data termasuk
          fold uji; imputasi/encoding dari seluruh data) — dievaluasi pada
          fold uji data ASLI agar bisa dibandingkan;
    (ii)  SMOTE hanya di dalam fold training (imblearn, preprocessing per fold);
    (iii) tanpa SMOTE + class_weight='balanced'.
    Metrik: F1, recall, balanced accuracy, PR-AUC (pooled OOF @0.5 & @t-F1-opt).

(c) MULTI-SEED — protokol eval_improved versi ringkas (XGBoost, inner
    RandomizedSearchCV n_iter=6 cv=3, kalibrasi sigmoid, threshold F1 dari OOF
    10-fold) diulang untuk seed [42, 7, 123, 2024, 77] -> mean±std metrik utama.

metrics_nested.json ditulis ulang SEKSI PER SEKSI agar hasil parsial tetap
tersimpan bila runtime terpotong (target total < 12 menit).
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone

import numpy as np
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_eval import METRIC_KEYS, binary_metrics, load_dataset, select_threshold  # noqa: E402
from eval_improved import FoldBalancedXGBClassifier, build_preprocessor  # noqa: E402

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    HAS_IMBLEARN = True
except Exception:  # pragma: no cover
    HAS_IMBLEARN = False

warnings.filterwarnings("ignore")

ML_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(ML_DIR, "metrics_nested.json")
SEED = 42

# Metrik yang dilaporkan di laporan (subset METRIC_KEYS tanpa specificity)
REPORT_KEYS = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "mcc",
]


def now_s():
    return time.time()


def jsonable(params):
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


def write_json(payload):
    payload["generated_at"] = datetime.now(timezone.utc).isoformat()
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Spesifikasi model (ringkas: n_iter=6 agar total runtime < 12 menit)
# ---------------------------------------------------------------------------
def build_specs(num_cols, cat_cols, seed=SEED):
    def pipe(clf):
        return Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols)),
            ("scl", StandardScaler()),
            ("clf", clf),
        ])

    return {
        "logistic_regression": {
            "pipeline": pipe(LogisticRegression(max_iter=2000, class_weight="balanced",
                                                random_state=seed)),
            "dist": {"clf__C": loguniform(1e-2, 1e2)},
            "n_iter": 6,
        },
        "random_forest": {
            "pipeline": pipe(RandomForestClassifier(class_weight="balanced",
                                                    random_state=seed, n_jobs=1)),
            "dist": {"clf__n_estimators": randint(100, 401),
                     "clf__max_depth": [None, 5, 10, 20],
                     "clf__min_samples_leaf": [1, 2, 4],
                     "clf__max_features": ["sqrt", 0.5]},
            "n_iter": 6,
        },
        "xgboost": {
            "pipeline": pipe(FoldBalancedXGBClassifier(
                objective="binary:logistic", eval_metric="logloss",
                tree_method="hist", random_state=seed, n_jobs=1, verbosity=0)),
            "dist": {"clf__n_estimators": randint(100, 401),
                     "clf__max_depth": randint(3, 8),
                     "clf__learning_rate": loguniform(1e-2, 3e-1),
                     "clf__subsample": [0.7, 0.85, 1.0],
                     "clf__min_child_weight": [1, 3, 5]},
            "n_iter": 6,
        },
    }


def mean_std(records, keys):
    mean, std = {}, {}
    for k in keys:
        vals = [r["metrics"][k] for r in records]
        mean[k] = round(float(np.mean(vals)), 6)
        std[k] = round(float(np.std(vals)), 6)
    return mean, std


def cm_sum(records):
    cms = np.array([r["metrics"]["confusion_matrix"] for r in records], dtype=float)
    return np.sum(cms, axis=0).astype(int).tolist()


def pooled_metrics(records, keys):
    """Gabung prediksi seluruh fold; threshold diterapkan PER fold (milik fold itu)."""
    ys, ps, preds = [], [], []
    for r in records:
        ys.append(np.asarray(r["y_true"]))
        ps.append(np.asarray(r["y_prob"]))
        preds.append((np.asarray(r["y_prob"]) >= r["threshold"]).astype(int))
    y = np.concatenate(ys)
    prob = np.concatenate(ps)
    pred = np.concatenate(preds)
    # binary_metrics menghitung prediksi dari threshold; pakai threshold campuran
    # dengan trik: bangun ulang metrik manual dari prediksi per fold.
    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 balanced_accuracy_score, f1_score,
                                 matthews_corrcoef, precision_score, recall_score,
                                 roc_auc_score)
    out = {
        "n": int(len(y)),
        "positives_true": int(y.sum()),
        "accuracy": round(float(accuracy_score(y, pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 6),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y, prob)), 6),
        "pr_auc": round(float(average_precision_score(y, prob)), 6),
        "mcc": round(float(matthews_corrcoef(y, pred)), 6),
        "confusion_matrix": [[int(np.sum((y == 0) & (pred == 0))), int(np.sum((y == 0) & (pred == 1)))],
                             [int(np.sum((y == 1) & (pred == 0))), int(np.sum((y == 1) & (pred == 1)))]],
    }
    return out


# ---------------------------------------------------------------------------
# (a) NESTED CV — stroke, outer 5 fold
# ---------------------------------------------------------------------------
def nested_cv_stroke():
    t0 = now_s()
    X, y, cat_cols, num_cols = load_dataset("stroke")
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    specs = build_specs(num_cols, cat_cols, seed=SEED)
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    per_model = {name: [] for name in specs}
    selected_families, selected_records = [], []

    for f, (tr, te) in enumerate(outer.split(X, y)):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_te, y_te = X.iloc[te], y.iloc[te]
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

        inner_auc, best_est, best_params = {}, {}, {}
        for name, spec in specs.items():
            search = RandomizedSearchCV(
                spec["pipeline"], spec["dist"], n_iter=spec["n_iter"],
                cv=inner, scoring="roc_auc", random_state=SEED,
                n_jobs=2, refit=True, error_score="raise",
            )
            search.fit(X_tr, y_tr)
            inner_auc[name] = round(float(search.best_score_), 6)
            best_est[name] = search.best_estimator_
            best_params[name] = jsonable(search.best_params_)

        winner = max(inner_auc, key=inner_auc.get)
        selected_families.append(winner)
        print(f"  [nested fold {f}] inner AUC={inner_auc} -> terpilih: {winner}", flush=True)

        for name in specs:
            # Threshold F1 dari OOF HANYA data training fold (kalibrasi per sub-fold)
            oof = np.zeros(len(tr), dtype=float)
            thr_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
            for sub_tr, sub_te in thr_cv.split(X_tr, y_tr):
                cal = CalibratedClassifierCV(clone(best_est[name]),
                                             method="sigmoid", cv=3)
                cal.fit(X_tr.iloc[sub_tr], y_tr.iloc[sub_tr])
                oof[sub_te] = cal.predict_proba(X_tr.iloc[sub_te])[:, 1]
            t_f1, f1_val = select_threshold(y_tr.to_numpy(), oof, mode="f1")

            # Model final fold: kalibrasi sigmoid pada SELURUH data training fold
            cal_final = CalibratedClassifierCV(clone(best_est[name]),
                                               method="sigmoid", cv=3)
            cal_final.fit(X_tr, y_tr)
            prob = cal_final.predict_proba(X_te)[:, 1]
            m = binary_metrics(y_te.to_numpy(), prob, threshold=t_f1)

            rec = {"fold": f, "threshold": t_f1, "threshold_train_oof_f1": f1_val,
                   "inner_best_roc_auc": inner_auc[name],
                   "best_params": best_params[name],
                   "metrics": m,
                   "y_true": [int(v) for v in y_te.to_numpy()],
                   "y_prob": [float(v) for v in prob]}
            per_model[name].append(rec)
            if name == winner:
                selected_records.append(rec)

    def pack(records, families=None):
        mean, std = mean_std(records, METRIC_KEYS)
        return {
            "n_folds": len(records),
            "thresholds_per_fold": [r["threshold"] for r in records],
            "metrics_mean": mean,
            "metrics_std": std,
            "confusion_matrix_aggregate": cm_sum(records),
            "metrics_pooled_oof_per_fold_threshold": pooled_metrics(records, METRIC_KEYS),
            "per_fold_threshold_f1_train_oof": [r["threshold"] for r in records],
            "per_fold_best_params": [r["best_params"] for r in records],
            "per_fold_inner_best_roc_auc": [r["inner_best_roc_auc"] for r in records],
            **({"families_selected_per_fold": families} if families else {}),
        }

    result = {
        "config": {
            "dataset": "stroke (5110 baris, 249 positif / 4,87%)",
            "outer_cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
            "inner_tuning": "RandomizedSearchCV(n_iter=6, StratifiedKFold(3, shuffle, rs=42), "
                            "scoring=roc_auc) di DALAM tiap fold training",
            "families": ["logistic_regression", "random_forest", "xgboost"],
            "family_selection": "inner ROC-AUC terbaik per outer fold",
            "calibration": "CalibratedClassifierCV(method='sigmoid', cv=3) — "
                           "dilatih hanya pada data training fold",
            "threshold": "argmax F1 pada OOF data training fold (3-fold internal)",
            "random_state": SEED,
            "n_samples": int(len(y)),
            "n_positive": int(y.sum()),
        },
        "per_model": {name: pack(recs) for name, recs in per_model.items()},
        "selected_per_fold": pack(selected_records, selected_families),
        "family_selection_counts": {
            nm: int(selected_families.count(nm)) for nm in specs
        },
        "runtime_seconds": round(now_s() - t0, 2),
    }
    return result


# ---------------------------------------------------------------------------
# (b) ABLASI SMOTE — stroke, 10-fold, LogisticRegression
# ---------------------------------------------------------------------------
def ablation_smote():
    if not HAS_IMBLEARN:
        return {"status": "GAGAL — imblearn tidak tersedia", "conditions": {}}
    t0 = now_s()
    X, y, cat_cols, num_cols = load_dataset("stroke")
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    y_arr = y.to_numpy()
    folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED).split(X, y))
    lr = lambda: LogisticRegression(max_iter=2000, random_state=SEED)  # noqa: E731

    conditions = {}

    # --- (i) SMOTE global SEBELUM fold (leakage gaya literatur) --------------
    # Preprocessing di-fit pada SELURUH data (bocor), tetangga minoritas SMOTE
    # diambil dari SELURUH data (termasuk fold uji). Evaluasi tetap pada fold
    # uji data ASLI agar kondisi ini bisa dibandingkan langsung.
    ct_global = build_preprocessor(num_cols, cat_cols)
    Xg = np.asarray(ct_global.fit_transform(X), dtype=float)
    min_idx = np.where(y_arr == 1)[0]
    nn = NearestNeighbors(n_neighbors=min(6, len(min_idx)))
    nn.fit(Xg[min_idx])
    _, ind = nn.kneighbors(Xg[min_idx])
    kn = ind[:, 1:]  # buang diri sendiri
    prob = np.zeros(len(y_arr), dtype=float)
    for f, (tr, te) in enumerate(folds):
        maj = tr[y_arr[tr] == 0]
        minr = tr[y_arr[tr] == 1]
        n_syn = len(maj) - len(minr)
        rng = np.random.default_rng(SEED + f)
        anchors = rng.choice(minr, size=n_syn, replace=True)
        pos = np.searchsorted(min_idx, anchors)
        pick = kn[pos, rng.integers(0, kn.shape[1], size=n_syn)]
        u = rng.uniform(0.0, 1.0, size=(n_syn, 1))
        syn = Xg[anchors] + u * (Xg[pick] - Xg[anchors])
        X_tr = np.vstack([Xg[tr], syn])
        y_tr = np.concatenate([y_arr[tr], np.ones(n_syn, dtype=int)])
        clf = lr()
        clf.fit(X_tr, y_tr)
        prob[te] = clf.predict_proba(Xg[te])[:, 1]
    conditions["smote_global_leaky"] = {
        "note": "preprocessing global + SMOTE global (tetangga dari seluruh data "
                "termasuk fold uji); dievaluasi pada fold uji data asli",
        "oof_prob": prob.copy(),
    }

    # --- (ii) SMOTE hanya di dalam fold training ----------------------------
    prob = np.zeros(len(y_arr), dtype=float)
    for tr, te in folds:
        ct = build_preprocessor(num_cols, cat_cols)
        X_tr = ct.fit_transform(X.iloc[tr])
        X_te = ct.transform(X.iloc[te])
        X_res, y_res = SMOTE(random_state=SEED).fit_resample(X_tr, y_arr[tr])
        clf = lr()
        clf.fit(X_res, y_res)
        prob[te] = clf.predict_proba(X_te)[:, 1]
    conditions["smote_infold"] = {
        "note": "SMOTE hanya pada data training tiap fold (imblearn), "
                "preprocessing per fold",
        "oof_prob": prob.copy(),
    }

    # --- (iii) tanpa SMOTE + class_weight balanced --------------------------
    prob = np.zeros(len(y_arr), dtype=float)
    for tr, te in folds:
        ct = build_preprocessor(num_cols, cat_cols)
        X_tr = ct.fit_transform(X.iloc[tr])
        X_te = ct.transform(X.iloc[te])
        clf = LogisticRegression(max_iter=2000, class_weight="balanced",
                                 random_state=SEED)
        clf.fit(X_tr, y_arr[tr])
        prob[te] = clf.predict_proba(X_te)[:, 1]
    conditions["class_weight_no_smote"] = {
        "note": "tanpa SMOTE, LogisticRegression class_weight='balanced'",
        "oof_prob": prob.copy(),
    }

    out = {}
    for name, c in conditions.items():
        prob = c.pop("oof_prob")
        t_f1, _ = select_threshold(y_arr, prob, mode="f1")
        m05 = binary_metrics(y_arr, prob, threshold=0.5)
        mf1 = binary_metrics(y_arr, prob, threshold=t_f1)
        # mean±std per fold pada threshold t_f1
        fold_ms = []
        for tr, te in folds:
            fold_ms.append(binary_metrics(y_arr[te], prob[te], threshold=t_f1))
        fold_mean = {k: round(float(np.mean([m[k] for m in fold_ms])), 6)
                     for k in ["f1", "recall", "balanced_accuracy", "pr_auc"]}
        fold_std = {k: round(float(np.std([m[k] for m in fold_ms])), 6)
                    for k in ["f1", "recall", "balanced_accuracy", "pr_auc"]}
        out[name] = {
            **c,
            "threshold_opt_f1_pooled_oof": t_f1,
            "oof_metrics_t05": m05,
            "oof_metrics_t_opt_f1": mf1,
            "per_fold_mean_at_t_opt_f1": fold_mean,
            "per_fold_std_at_t_opt_f1": fold_std,
        }

    return {
        "config": {
            "dataset": "stroke",
            "cv": "StratifiedKFold(n_splits=10, shuffle=True, random_state=42)",
            "model": "LogisticRegression(max_iter=2000) — identik di semua kondisi",
            "conditions": {
                "smote_global_leaky": "SMOTE + preprocessing SEBELUM fold (leakage)",
                "smote_infold": "SMOTE hanya di fold training",
                "class_weight_no_smote": "tanpa SMOTE, class_weight='balanced'",
            },
            "random_state": SEED,
        },
        "conditions": out,
        "runtime_seconds": round(now_s() - t0, 2),
    }


# ---------------------------------------------------------------------------
# (c) MULTI-SEED — protokol eval_improved versi ringkas (XGBoost)
# ---------------------------------------------------------------------------
def multiseed():
    t0 = now_s()
    X, y, cat_cols, num_cols = load_dataset("stroke")
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    seeds = [42, 7, 123, 2024, 77]
    per_seed = {}

    for s in seeds:
        t_s = now_s()
        spec = build_specs(num_cols, cat_cols, seed=s)["xgboost"]
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=s)
        search = RandomizedSearchCV(
            spec["pipeline"], spec["dist"], n_iter=spec["n_iter"], cv=inner,
            scoring="roc_auc", random_state=s, n_jobs=2, refit=True,
            error_score="raise",
        )
        search.fit(X, y)
        best = search.best_estimator_

        outer = StratifiedKFold(n_splits=10, shuffle=True, random_state=s)
        prob = np.zeros(len(y), dtype=float)
        for tr, te in outer.split(X, y):
            cal = CalibratedClassifierCV(clone(best), method="sigmoid", cv=3)
            cal.fit(X.iloc[tr], y.iloc[tr])
            prob[te] = cal.predict_proba(X.iloc[te])[:, 1]
        t_f1, _ = select_threshold(y.to_numpy(), prob, mode="f1")
        m05 = binary_metrics(y.to_numpy(), prob, threshold=0.5)
        mf1 = binary_metrics(y.to_numpy(), prob, threshold=t_f1)
        per_seed[str(s)] = {
            "seed": s,
            "inner_best_roc_auc": round(float(search.best_score_), 6),
            "threshold_opt_f1": t_f1,
            "best_params": jsonable(search.best_params_),
            "oof_metrics_t05": m05,
            "oof_metrics_t_opt_f1": mf1,
            "runtime_seconds": round(now_s() - t_s, 2),
        }
        print(f"  [multiseed {s}] AUC={m05['roc_auc']:.4f} F1@{t_f1}={mf1['f1']:.4f} "
              f"({per_seed[str(s)]['runtime_seconds']}s)", flush=True)

    keys_main = ["f1", "balanced_accuracy", "roc_auc", "mcc"]
    summary = {}
    for tag in ("oof_metrics_t_opt_f1", "oof_metrics_t05"):
        summary[tag] = {}
        for k in keys_main:
            vals = [per_seed[str(s)][tag][k] for s in seeds]
            summary[tag][k] = {
                "mean": round(float(np.mean(vals)), 6),
                "std": round(float(np.std(vals)), 6),
                "min": round(float(np.min(vals)), 6),
                "max": round(float(np.max(vals)), 6),
                "values": [round(float(v), 6) for v in vals],
            }

    return {
        "config": {
            "protocol": "eval_improved.py versi ringkas: XGBoost + "
                        "RandomizedSearchCV(n_iter=6, inner StratifiedKFold(3)) + "
                        "CalibratedClassifierCV(sigmoid, cv=3) per fold + "
                        "threshold argmax-F1 dari OOF 10-fold",
            "dataset": "stroke",
            "outer_cv": "StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)",
            "seeds": seeds,
            "note": "seed mengendalikan shuffle CV, random_state pencarian & XGBoost",
        },
        "seeds": per_seed,
        "summary": summary,
        "runtime_seconds": round(now_s() - t0, 2),
    }


def main():
    t_start = now_s()
    payload = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as fh:
            payload = json.load(fh)

    print("[1/3] nested CV stroke ...", flush=True)
    payload["nested"] = nested_cv_stroke()
    payload["runtime_seconds_total"] = round(now_s() - t_start, 2)
    write_json(payload)
    print(f"[1/3] selesai {payload['nested']['runtime_seconds']}s", flush=True)

    print("[2/3] ablasi SMOTE ...", flush=True)
    payload["ablation_smote"] = ablation_smote()
    payload["runtime_seconds_total"] = round(now_s() - t_start, 2)
    write_json(payload)
    print(f"[2/3] selesai {payload['ablation_smote']['runtime_seconds']}s", flush=True)

    print("[3/3] multi-seed ...", flush=True)
    payload["multiseed"] = multiseed()
    payload["runtime_seconds_total"] = round(now_s() - t_start, 2)
    write_json(payload)
    print(f"[3/3] selesai {payload['multiseed']['runtime_seconds']}s", flush=True)

    print(f"[nested_eval] total {payload['runtime_seconds_total']}s -> metrics_nested.json")


if __name__ == "__main__":
    main()
