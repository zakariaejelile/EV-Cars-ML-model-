"""
CHARTS ROUTES — paste these into app.py
before the  `if __name__ == "__main__":` line
"""

import numpy as np   # add this at the top of app.py if not already there

# ── Charts page ─────────────────────────────────────────────────────────────

@app.route("/charts")
def charts():
    return render_template("charts.html")


@app.route("/api/chart-data")
def chart_data():
    """Load the dataset and return all chart data as JSON."""
    import os, pandas as pd, numpy as np

    CSV_PATH = os.path.join("data", "ev_data.csv")

    COLUMN_MAP = {
        "Model Year":            "model_year",
        "Make":                  "make",
        "Electric Vehicle Type": "ev_type",
        "City":                  "city",
        "Electric Range":        "electric_range",
        "Base MSRP":             "base_msrp",
    }

    # ── Load & clean ──────────────────────────────────────────────────────
    df = pd.read_csv(CSV_PATH)
    df = df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})
    df.columns = [c.lower().strip().replace(" ", "_") for c in df.columns]

    for col in ["make", "city", "ev_type"]:
        if col in df.columns:
            df[col] = df[col].str.strip().str.upper()

    df["model_year"]     = pd.to_numeric(df["model_year"],     errors="coerce")
    df["electric_range"] = pd.to_numeric(df["electric_range"], errors="coerce")
    df["base_msrp"]      = pd.to_numeric(df["base_msrp"],      errors="coerce")

    # Full dataset (no MSRP filter) for year/make charts
    df_full = df.dropna(subset=["model_year", "electric_range"])

    # MSRP-filtered dataset for price charts
    df_price = df_full[df_full["base_msrp"] > 0].copy()
    df_price = df_price[df_price["base_msrp"] <= df_price["base_msrp"].quantile(0.99)]

    # ── Recreate labels (same logic as train.py) ──────────────────────────
    if len(df_price) > 0:
        df_price["city_msrp_rank"]  = df_price.groupby("city")["base_msrp"].rank(pct=True)
        df_price["make_range_rank"] = df_price.groupby("make")["electric_range"].rank(pct=True)
        df_price["value_score"]     = (df_price["electric_range"] / df_price["base_msrp"]) * 10_000
        score = (
            (df_price["city_msrp_rank"]  < 0.40).astype(int) +
            (df_price["make_range_rank"] > 0.50).astype(int) +
            (df_price["value_score"] > df_price["value_score"].median()).astype(int)
        )
        df_price["good_deal"] = (score >= 2).astype(int)

    # ── 1. Deal counts ────────────────────────────────────────────────────
    good_count = int(df_price["good_deal"].sum()) if len(df_price) > 0 else 0
    not_count  = len(df_price) - good_count

    # ── 2. Year counts (full dataset) ─────────────────────────────────────
    year_counts = (
        df_full["model_year"]
        .dropna().astype(int)
        .value_counts().sort_index()
    )
    year_data = [{"year": int(y), "count": int(c)} for y, c in year_counts.items()]

    # ── 3. MSRP histogram ─────────────────────────────────────────────────
    msrp_vals = df_price["base_msrp"].dropna()
    msrp_bins = np.linspace(msrp_vals.min(), msrp_vals.max(), 20)
    msrp_hist, edges = np.histogram(msrp_vals, bins=msrp_bins)
    msrp_data = [{"bin": int(edges[i]), "count": int(msrp_hist[i])}
                 for i in range(len(msrp_hist))]

    # ── 4. Range histogram ────────────────────────────────────────────────
    range_vals = df_full["electric_range"].dropna()
    range_bins = np.linspace(range_vals.min(), range_vals.max(), 20)
    range_hist, redges = np.histogram(range_vals, bins=range_bins)
    range_data = [{"bin": int(redges[i]), "count": int(range_hist[i])}
                  for i in range(len(range_hist))]

    # ── 5. Top makes ──────────────────────────────────────────────────────
    top_makes = df_full["make"].value_counts().head(10)
    makes_data = [{"make": m.title(), "count": int(c)} for m, c in top_makes.items()]


    # ── 6. City median MSRP ───────────────────────────────────────────────
    top_cities = df_price["city"].value_counts().head(10).index
    city_msrp  = (
        df_price[df_price["city"].isin(top_cities)]
        .groupby("city")["base_msrp"].median()
        .sort_values(ascending=False)
    )
    city_data = [{"city": c.title(), "median_msrp": int(v)} for c, v in city_msrp.items()]

    # ── 7. Scatter (sample 800 points max) ───────────────────────────────
    sample = df_price.sample(min(800, len(df_price)), random_state=42)
    scatter_data = [
        {
            "msrp":      int(row["base_msrp"]),
            "range":     int(row["electric_range"]),
            "good_deal": int(row["good_deal"]),
        }
        for _, row in sample.iterrows()
    ]

    # ── Summary numbers ───────────────────────────────────────────────────
    summary = {
        "total":      len(df_price),
        "good_deals": good_count,
        "good_pct":   round(good_count / len(df_price) * 100, 1) if len(df_price) > 0 else 0,
        "avg_msrp":   int(df_price["base_msrp"].mean()) if len(df_price) > 0 else 0,
        "avg_range":  int(df_price["electric_range"].mean()) if len(df_price) > 0 else 0,
    }

    return jsonify({
        "deal_counts": {"good_deal": good_count, "not_deal": not_count},
        "year_counts": year_data,
        "msrp_hist":   msrp_data,
        "range_hist":  range_data,
        "top_makes":   makes_data,
        "city_msrp":   city_data,
        "scatter":     scatter_data,
        "summary":     summary,
    })
