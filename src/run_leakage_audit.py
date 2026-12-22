"""Controlled 2x2 audit of AQI feature inclusion and imputation fit scope."""
import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
import xgboost
from sklearn.impute import KNNImputer
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from models import build_tabular_capsnet, margin_loss
from utils import save_confusion_matrix, save_history

POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3",
              "Benzene", "Toluene", "Xylene"]
SEEDS = [42, 43, 44]
EPOCHS = 50
BATCH = 64


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def metrics(y, pred):
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, average="weighted", zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(
        y, pred, average="macro", zero_division=0)
    return {"accuracy": 100 * accuracy_score(y, pred),
            "precision_weighted": 100 * p, "recall_weighted": 100 * r,
            "f1_weighted": 100 * f, "precision_macro": 100 * pm,
            "recall_macro": 100 * rm, "f1_macro": 100 * fm}


def data(csv_path):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["AQI_Bucket"]).copy()
    dt = pd.to_datetime(df["Date"])
    df["Year"] = dt.dt.year
    df["Month"] = dt.dt.month
    df["City"] = LabelEncoder().fit_transform(df["City"].astype(str))
    y_enc = LabelEncoder()
    y = y_enc.fit_transform(df["AQI_Bucket"].astype(str))
    numeric = ["Year", "Month"] + POLLUTANTS
    return df, y, y_enc.classes_.tolist(), numeric


def run_capsnet(Xtr, ytr, Xte, n_classes, seed):
    set_seed(seed)
    model = build_tabular_capsnet(Xtr.shape[1], n_classes)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=margin_loss,
                  metrics=["accuracy"])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                            restore_best_weights=True)
    y_hot = tf.keras.utils.to_categorical(ytr, n_classes)
    history = model.fit(Xtr, y_hot, validation_split=0.1, epochs=EPOCHS,
                        batch_size=BATCH, callbacks=[stop], verbose=0)
    pred = model.predict(Xte, verbose=0).argmax(axis=1)
    return pred, history


def prepare(raw, train_idx, test_idx, feature_cols, imputation_scope):
    X = raw[feature_cols].to_numpy(dtype=np.float64)
    if imputation_scope == "global_before_split":
        Xi = KNNImputer(n_neighbors=5).fit_transform(X)
        Xtr, Xte = Xi[train_idx], Xi[test_idx]
    elif imputation_scope == "fit_on_train_only":
        imp = KNNImputer(n_neighbors=5).fit(X[train_idx])
        Xtr, Xte = imp.transform(X[train_idx]), imp.transform(X[test_idx])
    else:
        raise ValueError(imputation_scope)
    scaler = StandardScaler().fit(Xtr)
    return scaler.transform(Xtr), scaler.transform(Xte)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df, y, classes, numeric = data(args.csv)
    n_classes = len(classes)
    if n_classes != 6:
        raise ValueError(f"Expected six target classes; found {n_classes}")
    common = numeric + ["City"]
    all_rows = []
    for seed in SEEDS:
        # Identical stratified indices are used in all four factorial conditions.
        idx = np.arange(len(y))
        tr, te = train_test_split(idx, test_size=0.3, stratify=y,
                                  random_state=seed)
        for include_aqi in (True, False):
            feature_cols = common + (["AQI"] if include_aqi else [])
            for scope in ("global_before_split", "fit_on_train_only"):
                condition = f"aqi_{'included' if include_aqi else 'excluded'}__imputer_{scope}"
                Xtr, Xte = prepare(df, tr, te, feature_cols, scope)
                ytr, yte = y[tr], y[te]
                for model_name in ("XGBoost", "CapsuleNet"):
                    set_seed(seed)
                    start = time.time()
                    if model_name == "XGBoost":
                        clf = XGBClassifier(n_estimators=200, max_depth=6,
                            learning_rate=0.1, tree_method="hist", n_jobs=-1,
                            random_state=seed, eval_metric="mlogloss", verbosity=0)
                        clf.fit(Xtr, ytr)
                        pred = clf.predict(Xte)
                        history = None
                    else:
                        pred, history = run_capsnet(Xtr, ytr, Xte, n_classes, seed)
                    elapsed = time.time() - start
                    row = {"condition": condition, "aqi_included": include_aqi,
                           "imputation_scope": scope, "seed": seed,
                           "model": model_name, "n_features": len(feature_cols),
                           "train_n": len(tr), "test_n": len(te),
                           "train_seconds": elapsed, **metrics(yte, pred)}
                    all_rows.append(row)
                    print(json.dumps({"done": row}, sort_keys=True), flush=True)
                    if seed == SEEDS[0]:
                        save_confusion_matrix(yte, pred, classes,
                            str(out / f"{condition}_{model_name}_confusion.png"),
                            f"{model_name}: {condition}")
                        if history is not None:
                            save_history(history,
                                str(out / f"{condition}_{model_name}_history.png"),
                                f"{model_name}: {condition}")
                    if model_name == "CapsuleNet":
                        tf.keras.backend.clear_session()
    raw_results = pd.DataFrame(all_rows)
    raw_results.to_csv(out / "factorial_runs.csv", index=False)
    metric_cols = ["accuracy", "f1_weighted", "f1_macro", "precision_macro",
                   "recall_macro", "train_seconds"]
    summary = raw_results.groupby(["condition", "aqi_included", "imputation_scope",
                                   "model"])[metric_cols].agg(["mean", "std"]).round(3)
    summary.to_csv(out / "factorial_summary.csv")
    # Paired main effects are computed on matched (seed, model, other-factor) cells.
    effect_rows = []
    for model_name in raw_results.model.unique():
        sub = raw_results[raw_results.model == model_name]
        for metric in ("accuracy", "f1_weighted", "f1_macro"):
            for scope in ("global_before_split", "fit_on_train_only"):
                p = sub[sub.imputation_scope == scope].pivot(index="seed", columns="aqi_included", values=metric)
                if True in p.columns and False in p.columns:
                    for seed, delta in (p[True] - p[False]).items():
                        effect_rows.append({"model": model_name, "metric": metric,
                          "factor": "include_AQI", "stratum": scope, "seed": seed,
                          "paired_delta_pp": delta})
            for incl in (True, False):
                p = sub[sub.aqi_included == incl].pivot(index="seed", columns="imputation_scope", values=metric)
                if "global_before_split" in p.columns and "fit_on_train_only" in p.columns:
                    for seed, delta in (p["global_before_split"] - p["fit_on_train_only"]).items():
                        effect_rows.append({"model": model_name, "metric": metric,
                          "factor": "global_vs_train_only_imputation", "stratum": f"aqi_included={incl}",
                          "seed": seed, "paired_delta_pp": delta})
    effect_df = pd.DataFrame(effect_rows)
    effect_df.to_csv(out / "paired_factor_effects_by_seed.csv", index=False)
    effect_summary = effect_df.groupby(["model", "metric", "factor", "stratum"])["paired_delta_pp"].agg(["mean", "std", "count"]).round(3)
    effect_summary.to_csv(out / "paired_factor_effects_summary.csv")
    env = {"python": platform.python_version(), "tensorflow": tf.__version__,
           "scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__,
           "pandas": pd.__version__, "numpy": np.__version__,
           "gpu_devices": [d.name for d in tf.config.list_physical_devices("GPU")],
           "seeds": SEEDS, "epochs": EPOCHS, "batch_size": BATCH,
           "knn_neighbors": 5, "split": "stratified 70/30 holdout per seed",
           "target_rows": len(df), "target_class_counts": {str(k): int(v) for k, v in pd.Series(y).value_counts().sort_index().items()},
           "target_classes": classes, "numeric_features": numeric,
           "feature_set_with_aqi": common + ["AQI"], "feature_set_without_aqi": common}
    (out / "environment.json").write_text(json.dumps(env, indent=2))
    print("Wrote results to", out.resolve(), flush=True)

if __name__ == "__main__":
    main()

