"""
train.py — EV Deal Predictor
==============================
Run this script ONCE to:
  1. Load and clean the Kaggle EV dataset
  2. Engineer features
  3. Label vehicles as "good deal" or not
  4. Train a Random Forest classifier
  5. Save model + scaler + metadata to /models/

Usage:
    python train.py                        # uses data/ev_data.csv by default
    python train.py --data path/to/file.csv
"""

import argparse
import json
import os
import pickle
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)

warnings.filterwarnings("ignore")

# ── Config ──────────────────────────────────────────────────────────────────

DATA_PATH  = os.path.join("data", "ev_data.csv")
MODEL_DIR  = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Columns expected from the WA State EV Population dataset (Kaggle)
# Rename mapping: original_name -> internal_name
COLUMN_MAP = {
    "Model Year":               "model_year",
    "Make":                     "make",
    "Model":                    "model",
    "Electric Vehicle Type":    "ev_type",
    "City":                     "city",
    "State":                    "state",
    "Electric Range":           "electric_range",
    "Base MSRP":                "base_msrp",
    "Clean Alternative Fuel Vehicle (CAFV) Eligibility": "cafv_eligible",
}


# ── 1. Load Data ─────────────────────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    print(f"\n📂  Loading data from: {path}")
    df = pd.read_csv(path)
    print(f"    Raw shape: {df.shape}")

    # Rename only columns that exist
    rename = {k: v for k, v in COLUMN_MAP.items() if k in df.columns}
    df = df.rename(columns=rename)

    # Lowercase column names for robustness
    df.columns = [c.lower().strip().replace(" ", "_") for c in df.columns]

    return df


# ── 2. Clean Data ────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("\n🧹  Cleaning data...")

    # Keep only rows where MSRP is known and > 0
    if "base_msrp" in df.columns:
        df = df[df["base_msrp"] > 0].copy()
    else:
        raise ValueError("Column 'Base MSRP' not found. Check your CSV column names.")

    # Drop rows with missing critical fields
    critical = ["model_year", "make", "city", "electric_range", "base_msrp"]
    df = df.dropna(subset=[c for c in critical if c in df.columns])

    # Clip outliers (remove top 1% MSRP — likely data errors)
    upper = df["base_msrp"].quantile(0.99)
    df = df[df["base_msrp"] <= upper]

    # Ensure numeric types
    df["model_year"]     = pd.to_numeric(df["model_year"],     errors="coerce")
    df["electric_range"] = pd.to_numeric(df["electric_range"], errors="coerce")
    df["base_msrp"]      = pd.to_numeric(df["base_msrp"],      errors="coerce")
    df = df.dropna(subset=["model_year", "electric_range", "base_msrp"])

    # Normalize text columns
    for col in ["make", "city", "ev_type"]:
        if col in df.columns:
            df[col] = df[col].str.strip().str.upper()

    print(f"    Clean shape: {df.shape}")
    return df


# ── 3. Feature Engineering ───────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame):
    print("\n⚙️   Engineering features...")

    # City-level & make-level aggregations
    city_avg_msrp  = df.groupby("city")["base_msrp"].median().to_dict()
    make_avg_range = df.groupby("make")["electric_range"].median().to_dict()

    global_avg_msrp  = df["base_msrp"].median()
    global_avg_range = df["electric_range"].median()

    df["city_avg_msrp"]  = df["city"].map(city_avg_msrp).fillna(global_avg_msrp)
    df["make_avg_range"] = df["make"].map(make_avg_range).fillna(global_avg_range)

    # Derived features
    df["age"]          = 2024 - df["model_year"]
    df["price_vs_avg"] = df["base_msrp"] / df["city_avg_msrp"]   # <1 = cheaper than city avg
    df["range_vs_avg"] = df["electric_range"] / df["make_avg_range"]  # >1 = better range than avg
    df["value_score"]  = (df["electric_range"] / df["base_msrp"]) * 10_000  # miles per $10k

    # EV type binary
    df["ev_type_bev"]  = (df["ev_type"] == "BEV").astype(int) if "ev_type" in df.columns else 0

    return df, city_avg_msrp, make_avg_range, global_avg_msrp, global_avg_range


# ── 4. Label Creation ────────────────────────────────────────────────────────


def create_labels(df: pd.DataFrame) -> pd.DataFrame:
    print("\n🏷️   Creating 'Good Deal' labels...")

    df["city_msrp_rank"]  = df.groupby("city")["base_msrp"].rank(pct=True)
    df["make_range_rank"] = df.groupby("make")["electric_range"].rank(pct=True)

    # Score from 0 to 3
    score = (
        (df["city_msrp_rank"]  < 0.40).astype(int) +
        (df["make_range_rank"] > 0.50).astype(int) +
        (df["age"] <= 5).astype(int)
    )

    df["good_deal"] = (score >= 2).astype(int)

    ratio = df["good_deal"].mean()
    print(f"    Good deals: {df['good_deal'].sum()} / {len(df)} ({ratio:.1%})")
    return df

'''
def create_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    A vehicle is a "Good Deal" (label=1) if it satisfies 3+ of these:
      - Price is below city median (price_vs_avg < 1.0)
      - Range is above make median (range_vs_avg > 1.0)
      - Value score is above global median
      - Vehicle is recent (age <= 4 years)
      - It's a BEV (not PHEV)
    This is a heuristic label — feel free to adjust thresholds!
    """
    print("\n🏷️   Creating 'Good Deal' labels...")

    value_median = df["value_score"].median()

    criteria = (
        (df["price_vs_avg"] < 1.0).astype(int) +
        (df["range_vs_avg"] > 1.0).astype(int) +
        (df["value_score"]  > value_median).astype(int) +
        (df["age"] <= 4).astype(int) +
        df["ev_type_bev"]
    )

    df["good_deal"] = (criteria >= 2).astype(int)

    ratio = df["good_deal"].mean()
    print(f"    Good deals: {df['good_deal'].sum()} / {len(df)} ({ratio:.1%})")
    return df

'''
# ── 5. Train Model ───────────────────────────────────────────────────────────

FEATURES = [
    "base_msrp",
    "model_year",
    "electric_range",
    "age",
    "price_vs_avg",
    "range_vs_avg",
    "value_score",
    "ev_type_bev",
]

def train_price_model(df: pd.DataFrame):
    """Train a regression model to predict fair MSRP."""
    print("\n💲  Training price regression model...")

    PRICE_FEATURES = [
        "model_year", "electric_range", "age",
        "range_vs_avg", "ev_type_bev",
    ]

    df_reg = df.dropna(subset=PRICE_FEATURES + ["base_msrp"])
    X = df_reg[PRICE_FEATURES].values
    y = df_reg["base_msrp"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    from sklearn.preprocessing import StandardScaler as SS
    price_scaler = SS()
    X_train_s = price_scaler.fit_transform(X_train)
    X_test_s  = price_scaler.transform(X_test)

    reg = RandomForestRegressor(
        n_estimators=100,
        max_depth=8,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1,
    )
    reg.fit(X_train_s, y_train)

    from sklearn.metrics import mean_absolute_error, r2_score
    y_pred = reg.predict(X_test_s)
    mae = mean_absolute_error(y_test, y_pred)
    r2  = r2_score(y_test, y_pred)
    print(f"    MAE: ${mae:,.0f}   R²: {r2:.3f}")

    return reg, price_scaler, PRICE_FEATURES, round(mae, 2), round(r2, 4)


def train_model(df: pd.DataFrame):
    print("\n🤖  Training model...")

    X = df[FEATURES].values
    y = df["good_deal"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,           # reduced from 10 — prevents deep memorization
        min_samples_leaf=20,   # increased from 5 — requires more support per leaf
        min_samples_split=40,  # forces splits to be meaningful
        max_features="sqrt",   # each tree sees random subset of features
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # ── Evaluation
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    acc   = accuracy_score(y_test, y_pred)
    auc   = roc_auc_score(y_test, y_prob)
    cv    = cross_val_score(clf, X_train, y_train, cv=5, scoring="accuracy")

    print(f"\n📊  Results:")
    print(f"    Accuracy  : {acc:.3f}")
    print(f"    ROC-AUC   : {auc:.3f}")
    print(f"    CV (5-fold): {cv.mean():.3f} ± {cv.std():.3f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Not a Deal', 'Good Deal'])}")

    # Feature importances
    importances = sorted(
        zip(FEATURES, clf.feature_importances_),
        key=lambda x: x[1], reverse=True
    )
    print("    Feature importances:")
    for feat, imp in importances:
        print(f"      {feat:<20} {imp:.3f}")

    performance = {
        "accuracy":  round(acc, 4),
        "roc_auc":   round(auc, 4),
        "cv_mean":   round(cv.mean(), 4),
        "cv_std":    round(cv.std(), 4),
        "n_train":   int(len(X_train)),
        "n_test":    int(len(X_test)),
        "features":  importances,
    }

    return clf, scaler, performance


# ── 6. Save Artifacts ────────────────────────────────────────────────────────

def save_artifacts(clf, scaler, meta: dict, price_reg=None, price_scaler=None):
    print("\n💾  Saving model artifacts...")

    with open(os.path.join(MODEL_DIR, "ev_deal_model.pkl"), "wb") as f:
        pickle.dump(clf, f)
    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(MODEL_DIR, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    if price_reg is not None:
        with open(os.path.join(MODEL_DIR, "price_model.pkl"), "wb") as f:
            pickle.dump(price_reg, f)
    if price_scaler is not None:
        with open(os.path.join(MODEL_DIR, "price_scaler.pkl"), "wb") as f:
            pickle.dump(price_scaler, f)

    print(f"    Saved to /{MODEL_DIR}/")


# ── Main ─────────────────────────────────────────────────────────────────────

def main(data_path: str):
    df = load_data(data_path)
    df = clean_data(df)
    df, city_avg_msrp, make_avg_range, global_avg_msrp, global_avg_range = engineer_features(df)
    df = create_labels(df)

    clf, scaler, performance = train_model(df)
    price_reg, price_scaler, price_features, price_mae, price_r2 = train_price_model(df)

    # Build metadata for the web app
    cities = sorted(df["city"].dropna().unique().tolist())
    makes  = sorted(df["make"].dropna().unique().tolist())

    meta = {
        "cities":           cities,
        "makes":            makes,
        "city_avg_msrp":    {k: round(v, 2) for k, v in city_avg_msrp.items()},
        "make_avg_range":   {k: round(v, 2) for k, v in make_avg_range.items()},
        "global_avg_msrp":  round(float(global_avg_msrp), 2),
        "global_avg_range": round(float(global_avg_range), 2),
        "performance":      performance,
        "price_model":      {"mae": price_mae, "r2": price_r2, "features": price_features},
        "n_samples":        len(df),
        "features":         FEATURES,
    }

    save_artifacts(clf, scaler, meta, price_reg, price_scaler)
    print("\n✅  Training complete! Now run:  python app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train EV Deal Predictor")
    parser.add_argument("--data", default=DATA_PATH, help="Path to CSV dataset")
    args = parser.parse_args()
    main(args.data)
