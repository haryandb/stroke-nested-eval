"""BASELINE "lazim tapi lemah" — meniru praktik evaluasi jurnal lokal.

Dijalankan dengan:  python3 baseline_leaky.py
Output: metrics.json (key "baseline") + artifacts/preds_baseline_<dataset>.json

Sengaja melemahkan protokol (SEMUA kelemahan didokumentasikan, bukan kecelakaan):

1. LEAKAGE DISENGAJA #1 — imputasi (median/mode) dihitung dari SELURUH data
   (fitur + statistik data uji ikut terpakai) SEBELUM train/test split.
2. LEAKAGE DISENGAJA #2 — one-hot encoding level kategori dihitung dari SELURUH
   data sebelum split.
3. Split 80/20 acak TANPA stratify (random_state=42) — pada data tidak seimbang
   (stroke 4,87% positif) jumlah kasus positif di data uji bisa menyimpang jauh
   dari proporsi populasi.
4. Model: RandomForestClassifier() default, tanpa tuning, tanpa CV.
5. Pelaporan: HANYA akurasi. Metrik lengkap tetap DIHITUNGLH di sini hanya demi
   perbandingan yang adil dengan protokol peningkatan (disimpan di metrics.json),
   tetapi praktik yang ditiru tidak pernah melaporkannya.

Ablasi leakage: pada run yang SAMA, model & split identik tetapi preprocessing
di-fit HANYA pada data latih (Pipeline sklearn tanpa leakage) → delta akurasi
mengukur besar efek leakage secara empiris.
"""

from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_eval import (  # noqa: E402
    DATASETS,
    RANDOM_STATE,
    binary_metrics,
    bootstrap_ci,
    load_dataset,
    now_s,
    read_metrics_json,
    save_predictions,
    write_metrics_json,
)

warnings.filterwarnings("ignore")
TEST_SIZE = 0.2


def fit_leaky(df: pd.DataFrame, target: str, drop_cols):
    """Preprocessing SEBELUM split (leakage disengaja) + RF default.

    Mengembalikan (y_pred, y_prob, test_indices, y_test, ablation_metrics, n_train).
    """
    y = df[target].astype(int)
    X = df.drop(columns=[target] + drop_cols)
    cat_cols = list(X.select_dtypes(include=["object", "category"]).columns)
    num_cols = [c for c in X.columns if c not in cat_cols]

    # --- LEAKAGE #1: statistik imputasi dari SELURUH data (termasuk data uji)
    medians = X[num_cols].median()
    X = X.copy()
    X[num_cols] = X[num_cols].fillna(medians)
    if cat_cols:
        modes = X[cat_cols].mode().iloc[0]
        X[cat_cols] = X[cat_cols].fillna(modes)
    # --- LEAKAGE #2: encoding level kategori dari SELURUH data
    X_enc = pd.get_dummies(X, columns=cat_cols, dummy_na=False)
    X_enc = X_enc.astype(float)

    # Split 80/20 acak TANPA stratify (kelemahan #3)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_enc, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True, stratify=None
    )
    rf = RandomForestClassifier(random_state=RANDOM_STATE)  # default, tanpa tuning
    rf.fit(X_tr, y_tr)
    test_idx = X_te.index.to_numpy()
    y_prob = rf.predict_proba(X_te)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    # --- Ablasi: pipeline identik, tetapi imputer/encoder fit HANYA di data latih.
    # Data latih mentah (masih ada NaN) dipakai langsung supaya imputer tidak
    # pernah melihat data uji.
    pre_specs = [("num", SimpleImputer(strategy="median"), num_cols)]
    if cat_cols:
        pre_specs.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    pipe_ok = Pipeline(
        [
            ("pre", ColumnTransformer(pre_specs, remainder="drop")),
            ("rf", RandomForestClassifier(random_state=RANDOM_STATE)),
        ]
    )
    df_tr = df.drop(columns=[target] + drop_cols).loc[X_tr.index]
    df_te = df.drop(columns=[target] + drop_cols).loc[X_te.index]
    pipe_ok.fit(df_tr, y_tr.loc[X_tr.index])
    abl_prob = pipe_ok.predict_proba(df_te)[:, 1]
    abl_metrics = binary_metrics(y_te.to_numpy(), abl_prob, threshold=0.5)

    return y_pred, y_prob, test_idx, y_te, abl_metrics, len(X_tr)


def run_one(key: str) -> dict:
    spec = DATASETS[key]
    df = pd.read_csv(spec["csv"])
    t0 = now_s()

    y_pred, y_prob, test_idx, y_te, abl, n_train = fit_leaky(
        df, spec["target"], spec["drop"]
    )
    # Metrik lengkap dihitung HANYA untuk perbandingan; praktik yang ditiru
    # hanya melaporkan "accuracy".
    full = binary_metrics(np.asarray(y_te), y_prob, threshold=0.5)
    ci = bootstrap_ci(np.asarray(y_te), y_prob, threshold=0.5, n_boot=2000)

    save_predictions(
        f"baseline_{key}",
        {
            "test_indices": [int(i) for i in test_idx],
            "y_true": [int(v) for v in np.asarray(y_te)],
            "y_pred": [int(v) for v in y_pred],
            "y_prob": [float(v) for v in y_prob],
        },
    )

    n_pos_test = int(np.asarray(y_te).sum())
    result = {
        "config": {
            "protocol": "80/20 random split TANPA stratify; preprocessing (median/mode impute + "
                        "one-hot) di-fit SEBELUM split (leakage disengaja); RandomForest default; "
                        "tanpa CV/tuning; pelaporan HANYA akurasi",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratify": None,
            "model": "RandomForestClassifier() (sklearn default, n_estimators=100)",
            "leakage_points": [
                "imputasi median/mode dari seluruh data (termasuk fold/uji)",
                "one-hot encoding level dari seluruh data",
            ],
            "n_train": int(n_train),
            "n_test": int(len(np.asarray(y_te))),
            "n_test_positive": n_pos_test,
            "test_positive_rate": round(n_pos_test / max(len(np.asarray(y_te)), 1), 4),
        },
        "reported_metric_by_protocol": {"accuracy": full["accuracy"]},
        "metrics_test_full": full,
        "bootstrap_ci_test": ci,
        "leakage_ablation_no_leak_same_split": {
            "note": "RF identik + split identik, preprocessing di-fit hanya pada data latih "
                    "(tanpa leakage). Delta accuracy = efek leakage yang terukur.",
            "metrics": abl,
            "delta_accuracy_leaky_minus_clean": round(full["accuracy"] - abl["accuracy"], 6),
        },
        "runtime_seconds": round(now_s() - t0, 2),
    }
    return result


def main():
    t_start = now_s()
    out = {}
    for key in DATASETS:
        print(f"[baseline] {key} ...", flush=True)
        out[key] = run_one(key)
        print(
            f"[baseline] {key}: accuracy={out[key]['metrics_test_full']['accuracy']} "
            f"(ablation tanpa leakage={out[key]['leakage_ablation_no_leak_same_split']['metrics']['accuracy']}) "
            f"test_pos={out[key]['config']['n_test_positive']}/{out[key]['config']['n_test']}",
            flush=True,
        )
    data = read_metrics_json()
    data["baseline"] = out
    data["baseline_runtime_seconds"] = round(now_s() - t_start, 2)
    write_metrics_json(data)
    print(f"[baseline] selesai dalam {data['baseline_runtime_seconds']}s -> metrics.json")


if __name__ == "__main__":
    main()
