"""
explore.py — Exploratory Data Analysis
=======================================
Run this BEFORE training to understand your dataset.
Generates charts saved to /notebooks/charts/

Usage:
    python explore.py
    python explore.py --data path/to/file.csv
"""

import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")   # no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

DATA_PATH  = os.path.join("data", "ev_data.csv")
OUT_DIR    = os.path.join("notebooks", "charts")
os.makedirs(OUT_DIR, exist_ok=True)

COLUMN_MAP = {
    "Model Year":            "model_year",
    "Make":                  "make",
    "Model":                 "model",
    "Electric Vehicle Type": "ev_type",
    "City":                  "city",
    "Electric Range":        "electric_range",
    "Base MSRP":             "base_msrp",
}


def load(path):
    df = pd.read_csv(path)
    df = df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})
    df.columns = [c.lower().strip().replace(" ", "_") for c in df.columns]
    df = df[df["base_msrp"] > 0].dropna(subset=["model_year", "electric_range", "base_msrp"])
    for col in ["make", "city", "ev_type"]:
        if col in df.columns:
            df[col] = df[col].str.strip().str.upper()
    return df


def eda(df):
    print("=" * 60)
    print("  EV DATASET — EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    print(f"\n  Rows   : {len(df):,}")
    print(f"  Columns: {df.shape[1]}")
    print(f"\n  Year range  : {int(df['model_year'].min())} – {int(df['model_year'].max())}")
    print(f"  MSRP range  : ${df['base_msrp'].min():,.0f} – ${df['base_msrp'].max():,.0f}")
    print(f"  Range (mi)  : {df['electric_range'].min():.0f} – {df['electric_range'].max():.0f}")
    print(f"\n  Top 10 cities:\n{df['city'].value_counts().head(10).to_string()}")
    print(f"\n  Top 10 makes:\n{df['make'].value_counts().head(10).to_string()}")
    if "ev_type" in df.columns:
        print(f"\n  EV Types:\n{df['ev_type'].value_counts().to_string()}")

    # ── Chart 1: MSRP distribution
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("EV Dataset — Overview", fontsize=16, fontweight="bold")

    axes[0, 0].hist(df["base_msrp"] / 1000, bins=50, color="#2ecc71", edgecolor="white")
    axes[0, 0].set_title("MSRP Distribution")
    axes[0, 0].set_xlabel("MSRP ($k)")

    axes[0, 1].hist(df["electric_range"], bins=50, color="#3498db", edgecolor="white")
    axes[0, 1].set_title("Electric Range Distribution")
    axes[0, 1].set_xlabel("Miles")

    top_makes = df["make"].value_counts().head(12)
    axes[1, 0].barh(top_makes.index[::-1], top_makes.values[::-1], color="#9b59b6")
    axes[1, 0].set_title("Top 12 Makes")

    year_counts = df["model_year"].value_counts().sort_index()
    axes[1, 1].bar(year_counts.index, year_counts.values, color="#e67e22")
    axes[1, 1].set_title("Vehicles by Model Year")
    axes[1, 1].set_xlabel("Year")

    plt.tight_layout()
    path1 = os.path.join(OUT_DIR, "overview.png")
    plt.savefig(path1, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\n  📊 Chart saved: {path1}")

    # ── Chart 2: MSRP by city
    top_cities = df["city"].value_counts().head(15).index
    city_msrp  = df[df["city"].isin(top_cities)].groupby("city")["base_msrp"].median().sort_values()

    fig, ax = plt.subplots(figsize=(10, 6))
    city_msrp.plot(kind="barh", ax=ax, color="#1abc9c")
    ax.set_title("Median MSRP by City (Top 15 Cities)")
    ax.set_xlabel("Median MSRP ($)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    plt.tight_layout()
    path2 = os.path.join(OUT_DIR, "msrp_by_city.png")
    plt.savefig(path2, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  📊 Chart saved: {path2}")

    # ── Chart 3: Range vs MSRP scatter
    sample = df.sample(min(2000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(
        sample["base_msrp"] / 1000,
        sample["electric_range"],
        alpha=0.4, c=sample["model_year"],
        cmap="viridis", edgecolors="none", s=30
    )
    plt.colorbar(scatter, ax=ax, label="Model Year")
    ax.set_xlabel("MSRP ($k)")
    ax.set_ylabel("Electric Range (mi)")
    ax.set_title("Range vs Price (colored by Year)")
    plt.tight_layout()
    path3 = os.path.join(OUT_DIR, "range_vs_price.png")
    plt.savefig(path3, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  📊 Chart saved: {path3}")

    print(f"\n  All charts saved to /{OUT_DIR}/")
    print("=" * 60)


def main(data_path):
    df = load(data_path)
    eda(df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA_PATH)
    args = parser.parse_args()
    main(args.data)
