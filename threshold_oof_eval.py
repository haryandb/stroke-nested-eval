"""PERBAIKAN B1 (review_JOIN.md): evaluasi threshold cross-fitted.

Dijalankan dengan:  python3 threshold_oof_eval.py   (tanpa argumen)
Output: metrics_threshold_policy.json

Temuan B1: pada ablasi dan multi-seed, threshold argmax-F1 dipilih pada OOF yang
SAMA dengan OOF yang dievaluasi -> F1 optimistik (in-sample). Skrip ini
menghitung ulang dengan threshold yang dipilih di DALAM data latih tiap fold
luar (cross-fitted), sehingga fold uji tidak pernah menentukan threshold.

Empat bagian (semua angka dari run aktual, seed mengikuti konvensi repo = 42):

(a) ablation_crossfit — stroke, LogisticRegression(max_iter=2000) identik di
    semua kondisi, outer StratifiedKFold(10, shuffle, rs=42). Tiap fold luar:
    bangun OOF prediksi pada DATA LATIH fold (inner StratifiedKFold(5, shuffle,
    rs=42)) -> t* = argmax-F1 -> evaluasi F1/recall/bal-acc/MCC pada fold uji.
    Kondisi (i) SMOTE global SEBELUM fold (leaky, mengikuti definisi lama:
    preprocessing fit pada seluruh data + tetangga SMOTE dari seluruh data,
    evaluasi tetap pada fold uji data asli), (ii) SMOTE hanya di inner-train,
    (iii) class_weight balanced. Laporkan pooled + mean±std per kondisi +
    threshold per fold. Pembanding lama: metrics_nested.json ablation_smote.

(b) multiseed_crossfit — XGBoost dengan best_params per seed DIAMBIL dari
    metrics_nested.json (tidak search ulang), protokol sama (outer 10-fold per
    seed, threshold dari inner-OOF data latih), seed [42, 7, 123, 2024, 77].
    Kalibrasi sigmoid mengikuti protokol lama. Pembanding lama: multiseed
    in-sample di metrics_nested.json.

(c) mcnemar_threshold_only (M1) — dari artifacts/preds_improved_stroke.json:
    McNemar khusus EFEK THRESHOLD pada model yang sama (XGBoost @0.5 vs
    XGBoost @t protokol) + McNemar dua model (RF baseline leaky vs XGBoost
    protokol, pembanding χ² 55,69 lama).

(d) claims_comparison — angka lama vs baru untuk tiga klaim naskah:
    "nested menurunkan F1 0,006–0,017", "ablasi menolak", "multi-seed stabil
    0,2801".

Replikabilitas: tanpa argumen, semua seed eksplisit, versi pustaka dicatat di
config. File ditulis per-seksi agar hasil parsial tersimpan bila runtime
terpotong (target < 15 menit).
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import scipy
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_eval import (  # noqa: E402
    binary_metrics,
    load_dataset,
    mcnemar_test,
    select_threshold,
)
from eval_improved import FoldBalancedXGBClassifier, build_preprocessor  # noqa: E402
from nested_eval import mean_std, pooled_metrics  # noqa: E402

try:
    from imblearn.over_sampling import SMOTE

    HAS_IMBLEARN = True
except Exception:  # pragma: no cover
    HAS_IMBLEARN = False

warnings.filterwarnings("ignore")

ML_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(ML_DIR, "metrics_threshold_policy.json")
METRICS_NESTED = os.path.join(ML_DIR, "metrics_nested.json")
METRICS = os.path.join(ML_DIR, "metrics.json")
SEED = 42
SEEDS = [42, 7, 123, 2024, 77]

# Metrik yang dilaporkan untuk ablasi & multiseed
REPORT_KEYS = ["f1", "recall", "balanced_accuracy", "mcc"]


def now_s():
    return time.time()


def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(payload):
    payload["generated_at"] = datetime.now(timezone.utc).isoformat()
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def lr_model(class_weight=None):
    kw = {"max_iter": 2000, "random_state": SEED}
    if class_weight is not None:
        kw["class_weight"] = class_weight
    return LogisticRegression(**kw)


# ---------------------------------------------------------------------------
# (a) ABLASI CROSS-FITTED
# ---------------------------------------------------------------------------
def make_condition_fit_predict(name, X, y_arr, num_cols, cat_cols):
    """Kembalikan f(train_idx, eval_idx, rng_seed) -> probabilitas pada eval.

    Prosedur tiap kondisi mengikuti definisi lama di nested_eval.ablation_smote
    agar pembandingnya setara (yang berubah hanya PEMILIHAN threshold).
    """
    if name == "smote_global_leaky":
        # Preprocessing fit pada SELURUH data (bocor) + tetangga SMOTE dari
        # seluruh data termasuk fold uji; sintetis hanya ditambahkan ke data
        # latih; evaluasi pada fold uji data ASLI.
        ct_global = build_preprocessor(num_cols, cat_cols)
        Xg = np.asarray(ct_global.fit_transform(X), dtype=float)
        min_idx = np.where(y_arr == 1)[0]
        nn = NearestNeighbors(n_neighbors=min(6, len(min_idx)))
        nn.fit(Xg[min_idx])
        _, ind = nn.kneighbors(Xg[min_idx])
        kn = ind[:, 1:]  # buang diri sendiri

        def fit_predict(tr, ev, rng_seed):
            maj = tr[y_arr[tr] == 0]
            minr = tr[y_arr[tr] == 1]
            n_syn = len(maj) - len(minr)
            rng = np.random.default_rng(rng_seed)
            anchors = rng.choice(minr, size=n_syn, replace=True)
            pos = np.searchsorted(min_idx, anchors)
            pick = kn[pos, rng.integers(0, kn.shape[1], size=n_syn)]
            u = rng.uniform(0.0, 1.0, size=(n_syn, 1))
            syn = Xg[anchors] + u * (Xg[pick] - Xg[anchors])
            X_tr = np.vstack([Xg[tr], syn])
            y_tr = np.concatenate([y_arr[tr], np.ones(n_syn, dtype=int)])
            clf = lr_model()
            clf.fit(X_tr, y_tr)
            return clf.predict_proba(Xg[ev])[:, 1]

        return fit_predict

    if name == "smote_infold":
        if not HAS_IMBLEARN:
            raise RuntimeError("imblearn tidak tersedia untuk kondisi smote_infold")

        def fit_predict(tr, ev, rng_seed):
            ct = build_preprocessor(num_cols, cat_cols)
            X_tr = ct.fit_transform(X.iloc[tr])
            X_ev = ct.transform(X.iloc[ev])
            X_res, y_res = SMOTE(random_state=SEED).fit_resample(X_tr, y_arr[tr])
            clf = lr_model()
            clf.fit(X_res, y_res)
            return clf.predict_proba(X_ev)[:, 1]

        return fit_predict

    if name == "class_weight_no_smote":

        def fit_predict(tr, ev, rng_seed):
            ct = build_preprocessor(num_cols, cat_cols)
            X_tr = ct.fit_transform(X.iloc[tr])
            X_ev = ct.transform(X.iloc[ev])
            clf = lr_model(class_weight="balanced")
            clf.fit(X_tr, y_arr[tr])
            return clf.predict_proba(X_ev)[:, 1]

        return fit_predict

    raise ValueError(f"kondisi tidak dikenal: {name}")


def ablation_crossfit():
    t0 = now_s()
    X, y, cat_cols, num_cols = load_dataset("stroke")
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    y_arr = y.to_numpy()
    outer = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    outer_splits = list(outer.split(X, y))
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    conditions = ["smote_global_leaky", "smote_infold", "class_weight_no_smote"]
    notes = {
        "smote_global_leaky": "preprocessing global + SMOTE global (tetangga dari "
                              "seluruh data termasuk fold uji); dievaluasi pada fold "
                              "uji data asli — threshold kini dari inner-OOF fold latih",
        "smote_infold": "SMOTE hanya pada data latih tiap fold (imblearn), "
                        "preprocessing per fold; threshold dari inner-OOF fold latih",
        "class_weight_no_smote": "tanpa SMOTE, LogisticRegression "
                                 "class_weight='balanced'; threshold dari inner-OOF fold latih",
    }

    out = {}
    for name in conditions:
        t_c = now_s()
        fit_predict = make_condition_fit_predict(name, X, y_arr, num_cols, cat_cols)
        records = []
        for f, (tr, te) in enumerate(outer_splits):
            # Threshold dari OOF HANYA data latih fold (inner 5-fold)
            oof_tr = np.zeros(len(tr), dtype=float)
            inner_splits = inner.split(X.iloc[tr], y.iloc[tr])
            for i, (itr, ival) in enumerate(inner_splits):
                oof_tr[ival] = fit_predict(tr[itr], tr[ival], SEED + 1000 + 10 * f + i)
            t_star, t_val = select_threshold(y_arr[tr], oof_tr, mode="f1")

            prob_te = fit_predict(tr, te, SEED + f)
            m = binary_metrics(y_arr[te], prob_te, threshold=t_star)
            records.append({
                "fold": f,
                "threshold": t_star,
                "threshold_train_inner_oof_f1": t_val,
                "metrics": m,
                "y_true": [int(v) for v in y_arr[te]],
                "y_prob": [float(v) for v in prob_te],
            })

        pooled = pooled_metrics(records, REPORT_KEYS + ["accuracy", "precision",
                                                        "specificity", "roc_auc", "pr_auc"])
        mean, std = mean_std(records, REPORT_KEYS)
        out[name] = {
            "note": notes[name],
            "thresholds_per_fold": [r["threshold"] for r in records],
            "threshold_mean": round(float(np.mean([r["threshold"] for r in records])), 6),
            "threshold_std": round(float(np.std([r["threshold"] for r in records])), 6),
            "pooled_metrics_per_fold_threshold": pooled,
            "metrics_mean": mean,
            "metrics_std": std,
            "runtime_seconds": round(now_s() - t_c, 2),
        }
        print(f"  [ablasi {name}] pooled F1={pooled['f1']:.6f} "
              f"recall={pooled['recall']:.6f} t/fold={out[name]['thresholds_per_fold']}",
              flush=True)

    return {
        "config": {
            "dataset": "stroke (5110 baris, 249 positif)",
            "model": "LogisticRegression(max_iter=2000) — identik di semua kondisi",
            "outer_cv": "StratifiedKFold(n_splits=10, shuffle=True, random_state=42)",
            "threshold_policy": "argmax-F1 dari OOF inner 5-fold HANYA pada data latih "
                                "tiap fold luar (cross-fitted); fold uji tidak "
                                "menentukan threshold",
            "conditions": notes,
            "random_state": SEED,
        },
        "conditions": out,
        "runtime_seconds": round(now_s() - t0, 2),
    }


# ---------------------------------------------------------------------------
# (b) MULTI-SEED CROSS-FITTED (XGBoost, best_params dari metrics_nested.json)
# ---------------------------------------------------------------------------
def multiseed_crossfit(nested):
    t0 = now_s()
    X, y, cat_cols, num_cols = load_dataset("stroke")
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    per_seed = {}

    old_seeds = nested["multiseed"]["seeds"]
    for s in SEEDS:
        t_s = now_s()
        best_params = old_seeds[str(s)]["best_params"]  # jangan search ulang
        params = {k.replace("clf__", ""): v for k, v in best_params.items()}
        base_clf = FoldBalancedXGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", random_state=s, n_jobs=1, verbosity=0, **params)
        pipe = Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols)),
            ("scl", StandardScaler()),
            ("clf", base_clf),
        ])

        outer = StratifiedKFold(n_splits=10, shuffle=True, random_state=s)
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        records = []
        for f, (tr, te) in enumerate(outer.split(X, y)):
            # Threshold dari kalibrasi OOF HANYA data latih fold (inner 5-fold)
            oof_tr = np.zeros(len(tr), dtype=float)
            for i, (itr, ival) in enumerate(inner.split(X.iloc[tr], y.iloc[tr])):
                cal = CalibratedClassifierCV(clone(pipe), method="sigmoid", cv=3)
                cal.fit(X.iloc[tr[itr]], y.iloc[tr[itr]])
                oof_tr[ival] = cal.predict_proba(X.iloc[tr[ival]])[:, 1]
            t_star, t_val = select_threshold(y.iloc[tr].to_numpy(), oof_tr, mode="f1")

            cal_final = CalibratedClassifierCV(clone(pipe), method="sigmoid", cv=3)
            cal_final.fit(X.iloc[tr], y.iloc[tr])
            prob_te = cal_final.predict_proba(X.iloc[te])[:, 1]

            m = binary_metrics(y.iloc[te].to_numpy(), prob_te, threshold=t_star)
            records.append({
                "fold": f,
                "threshold": t_star,
                "threshold_train_inner_oof_f1": t_val,
                "metrics": m,
                "y_true": [int(v) for v in y.iloc[te].to_numpy()],
                "y_prob": [float(v) for v in prob_te],
            })

        pooled = pooled_metrics(records, REPORT_KEYS + ["accuracy", "precision",
                                                        "specificity", "roc_auc", "pr_auc"])
        mean, std = mean_std(records, REPORT_KEYS)
        per_seed[str(s)] = {
            "seed": s,
            "best_params_from_metrics_nested": best_params,
            "thresholds_per_fold": [r["threshold"] for r in records],
            "pooled_metrics_per_fold_threshold": pooled,
            "metrics_mean": mean,
            "metrics_std": std,
            "runtime_seconds": round(now_s() - t_s, 2),
        }
        print(f"  [multiseed {s}] pooled F1={pooled['f1']:.6f} "
              f"t/fold={per_seed[str(s)]['thresholds_per_fold']}", flush=True)

    summary = {}
    for k in REPORT_KEYS + ["roc_auc", "pr_auc"]:
        vals = [per_seed[str(s)]["pooled_metrics_per_fold_threshold"][k] for s in SEEDS]
        summary[k] = {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals)), 6),
            "min": round(float(np.min(vals)), 6),
            "max": round(float(np.max(vals)), 6),
            "values_per_seed": [round(float(v), 6) for v in vals],
        }

    return {
        "config": {
            "dataset": "stroke",
            "model": "XGBoost + CalibratedClassifierCV(sigmoid, cv=3) per fold "
                     "(protokol lama), TANPA tuning ulang",
            "best_params": "diambil per seed dari metrics_nested.json multiseed "
                           "(RandomizedSearchCV lama, n_iter=6) — tidak search ulang",
            "outer_cv": "StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)",
            "threshold_policy": "argmax-F1 dari OOF inner 5-fold (kalibrasi per "
                                "sub-fold) HANYA pada data latih tiap fold luar",
            "seeds": SEEDS,
            "random_state": SEED,
        },
        "seeds": per_seed,
        "summary_pooled_per_seed": summary,
        "runtime_seconds": round(now_s() - t0, 2),
    }


# ---------------------------------------------------------------------------
# (c) McNEMAR THRESHOLD-ONLY (M1)
# ---------------------------------------------------------------------------
def mcnemar_threshold_only():
    t0 = now_s()
    imp = load_json(os.path.join(ML_DIR, "artifacts", "preds_improved_stroke.json"))
    base = load_json(os.path.join(ML_DIR, "artifacts", "preds_baseline_stroke.json"))
    y_true = np.asarray(imp["y_true"], dtype=int)

    # Model SAMA (XGBoost protokol), hanya threshold berbeda: 0.5 vs t protokol
    thr = mcnemar_test(y_true, np.asarray(imp["y_pred_t05"], dtype=int),
                       np.asarray(imp["y_pred_protocol"], dtype=int))
    # DUA model: RF baseline leaky @0.5 vs XGBoost protokol (pembanding lama χ² 55,69)
    two = mcnemar_test(y_true, np.asarray(base["y_pred"], dtype=int),
                       np.asarray(imp["y_pred_protocol"], dtype=int))

    old = load_json(METRICS)["improved"]["stroke"]["holdout"][
        "mcnemar_vs_baseline_protocol_vs_t05"]

    return {
        "source": "artifacts/preds_improved_stroke.json + preds_baseline_stroke.json "
                  "(test set 1022 baris, 62 positif)",
        "threshold_only_same_model": {
            "label": "McNemar THRESHOLD-ONLY — XGBoost @t=0.5 vs XGBoost @t protokol "
                     "(model & kalibrasi identik, hanya threshold berbeda)",
            "b_t05_better": thr["b_baseline_better"],
            "c_protocol_better": thr["c_improved_better"],
            "n_discordant": thr["n_discordant"],
            "chi2_yates": thr["statistic_yates"],
            "p_yates": thr["p_yates"],
            "p_exact_binomial": thr["p_exact_binomial"],
            "review_M1_derived_yates": 54.26,
            "note": "review M1 memperkirakan χ² Yates ≈ 54,26 dari confusion matrix; "
                    "angka di atas dihitung per sampel dari artefak prediksi",
        },
        "two_models_rf_vs_xgb_protocol": {
            "label": "McNemar DUA MODEL — RF baseline leaky @0.5 vs XGBoost protokol "
                     "(model, kalibrasi, dan threshold berbeda — angka lama naskah)",
            "b_baseline_better": two["b_baseline_better"],
            "c_protocol_better": two["c_improved_better"],
            "n_discordant": two["n_discordant"],
            "chi2_yates": two["statistic_yates"],
            "p_yates": two["p_yates"],
            "p_exact_binomial": two["p_exact_binomial"],
            "naskah_claimed_yates": 55.69,
            "metrics_json_yates_recheck": old["statistic_yates"],
        },
        "runtime_seconds": round(now_s() - t0, 2),
    }


# ---------------------------------------------------------------------------
# (d) PERBANDINGAN KLAIM LAMA vs BARU
# ---------------------------------------------------------------------------
def claims_comparison(nested, ablation, multiseed):
    # --- Klaim 1: "nested menurunkan F1 0,006–0,017"
    old_nonnested = load_json(METRICS)["improved"]["stroke"]["models"]
    old_deltas = {}
    for fam in ["logistic_regression", "random_forest", "xgboost"]:
        ins = old_nonnested[fam]["oof_metrics_t_opt_f1"]["f1"]
        nes = nested["nested"]["per_model"][fam][
            "metrics_pooled_oof_per_fold_threshold"]["f1"]
        old_deltas[fam] = round(ins - nes, 6)
    nested_xgb_pooled = nested["nested"]["per_model"]["xgboost"][
        "metrics_pooled_oof_per_fold_threshold"]["f1"]
    nested_xgb_mean = nested["nested"]["per_model"]["xgboost"]["metrics_mean"]["f1"]

    new_per_seed = [multiseed["seeds"][str(s)]["pooled_metrics_per_fold_threshold"]["f1"]
                    for s in SEEDS]
    new_deltas = {str(s): round(nested_xgb_pooled - f, 6)
                  for s, f in zip(SEEDS, new_per_seed)}

    # --- Klaim 2: ablasi "menolak" (urutan F1: global < in-fold < class_weight)
    old_abl = {k: v["oof_metrics_t_opt_f1"]["f1"]
               for k, v in nested["ablation_smote"]["conditions"].items()}
    new_abl = {k: v["pooled_metrics_per_fold_threshold"]["f1"]
               for k, v in ablation["conditions"].items()}
    old_order = sorted(old_abl, key=old_abl.get)
    new_order = sorted(new_abl, key=new_abl.get)

    # --- Klaim 3: "multi-seed stabil 0,2801 ± 0,0060"
    old_ms = nested["multiseed"]["summary"]["oof_metrics_t_opt_f1"]["f1"]
    new_ms = multiseed["summary_pooled_per_seed"]["f1"]

    return {
        "claim1_nested_menurunkan_f1": {
            "naskah": "nested cross-validasi menurunkan F1 0,006–0,017 dibanding "
                      "run non-nested (Kesimpulan; paragraf Hasil nested)",
            "old_method": "nested pooled OOF vs OOF in-sample non-nested "
                          "(threshold dipilih pada OOF yang sama -> pembanding optimistik)",
            "old_deltas_per_family": old_deltas,
            "old_range": [round(min(old_deltas.values()), 6),
                          round(max(old_deltas.values()), 6)],
            "new_method": "nested pooled OOF (out-of-sample, lama) vs multiseed "
                          "CROSS-FITTED pooled per seed (out-of-sample, baru); "
                          "XGBoost saja, hyperparam tetap best_params lama",
            "nested_xgb_pooled_f1": nested_xgb_pooled,
            "nested_xgb_mean_f1": nested_xgb_mean,
            "new_multiseed_crossfit_f1_per_seed": {str(s): f for s, f in zip(SEEDS, new_per_seed)},
            "new_deltas_nested_minus_crossfit": new_deltas,
            "new_range": [round(min(new_deltas.values()), 6),
                          round(max(new_deltas.values()), 6)],
        },
        "claim2_ablasi_menolak": {
            "naskah": "ablasi menolak dugaan: F1 SMOTE global (0,2744) < SMOTE "
                      "in-fold (0,2779) < class_weight (0,2843)",
            "old_insample_f1": old_abl,
            "old_order_low_to_high": old_order,
            "old_gap_max_minus_min": round(max(old_abl.values()) - min(old_abl.values()), 6),
            "new_crossfit_f1": new_abl,
            "new_order_low_to_high": new_order,
            "new_gap_max_minus_min": round(max(new_abl.values()) - min(new_abl.values()), 6),
            "order_unchanged": bool(old_order == new_order),
        },
        "claim3_multiseed_stabil": {
            "naskah": "multi-seed F1 stabil 0,2801 ± 0,0060 (rentang 0,2708–0,2892)",
            "old_insample": old_ms,
            "new_crossfit": new_ms,
            "std_ratio_new_over_old": round(new_ms["std"] / old_ms["std"], 6)
            if old_ms["std"] else None,
            "mean_shift_new_minus_old": round(new_ms["mean"] - old_ms["mean"], 6),
        },
    }


def main():
    t_start = now_s()
    nested = load_json(METRICS_NESTED)
    payload = {
        "config": {
            "purpose": "Perbaikan B1 review_JOIN.md: threshold argmax-F1 dipilih dari "
                       "OOF data latih fold (cross-fitted), bukan pada OOF yang sama "
                       "dengan yang dievaluasi",
            "dataset": "stroke",
            "random_state": SEED,
            "seeds_multiseed": SEEDS,
            "python": platform.python_version(),
            "library_versions": {
                "numpy": np.__version__,
                "pandas": __import__("pandas").__version__,
                "scikit_learn": sklearn.__version__,
                "scipy": scipy.__version__,
                "xgboost": __import__("xgboost").__version__,
                "imbalanced_learn": __import__("imblearn").__version__ if HAS_IMBLEARN else None,
            },
            "inputs": ["metrics_nested.json", "metrics.json",
                       "artifacts/preds_improved_stroke.json",
                       "artifacts/preds_baseline_stroke.json", "data/stroke.csv"],
        },
    }

    print("[1/4] ablasi cross-fitted ...", flush=True)
    payload["ablation_crossfit"] = ablation_crossfit()
    payload["runtime_seconds_total"] = round(now_s() - t_start, 2)
    write_json(payload)
    print(f"[1/4] selesai {payload['ablation_crossfit']['runtime_seconds']}s", flush=True)

    print("[2/4] multi-seed cross-fitted ...", flush=True)
    payload["multiseed_crossfit"] = multiseed_crossfit(nested)
    payload["runtime_seconds_total"] = round(now_s() - t_start, 2)
    write_json(payload)
    print(f"[2/4] selesai {payload['multiseed_crossfit']['runtime_seconds']}s", flush=True)

    print("[3/4] McNemar threshold-only (M1) ...", flush=True)
    payload["mcnemar_threshold_only"] = mcnemar_threshold_only()
    payload["runtime_seconds_total"] = round(now_s() - t_start, 2)
    write_json(payload)
    print(f"[3/4] selesai {payload['mcnemar_threshold_only']['runtime_seconds']}s", flush=True)

    print("[4/4] perbandingan klaim ...", flush=True)
    payload["claims_comparison"] = claims_comparison(
        nested, payload["ablation_crossfit"], payload["multiseed_crossfit"])
    payload["runtime_seconds_total"] = round(now_s() - t_start, 2)
    write_json(payload)
    print(f"[4/4] selesai -> {os.path.basename(OUT_JSON)} "
          f"(total {payload['runtime_seconds_total']}s)")


if __name__ == "__main__":
    main()
