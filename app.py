"""
EV Deal Predictor - Flask Web Application
==========================================
Main entry point for the web interface.
"""

from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd
import os
import json
import numpy as np

app = Flask(__name__)

# ── Load model & artifacts ──────────────────────────────────────────────────
MODEL_PATH        = os.path.join("models", "ev_deal_model.pkl")
SCALER_PATH       = os.path.join("models", "scaler.pkl")
META_PATH         = os.path.join("models", "model_meta.json")
PRICE_MODEL_PATH  = os.path.join("models", "price_model.pkl")
PRICE_SCALER_PATH = os.path.join("models", "price_scaler.pkl")

model, scaler, meta = None, None, {}
price_model, price_scaler = None, None

def load_artifacts():
    global model, scaler, meta, price_model, price_scaler
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH,  "rb") as f: model  = pickle.load(f)
        with open(SCALER_PATH, "rb") as f: scaler = pickle.load(f)
        with open(META_PATH,   "r")  as f: meta   = json.load(f)
        print("✅  Model loaded successfully.")
    else:
        print("⚠️   No trained model found — run train.py first.")
    if os.path.exists(PRICE_MODEL_PATH):
        with open(PRICE_MODEL_PATH,  "rb") as f: price_model  = pickle.load(f)
        with open(PRICE_SCALER_PATH, "rb") as f: price_scaler = pickle.load(f)
        print("✅  Price model loaded.")

load_artifacts()


# ── Routes ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    cities = meta.get("cities", [])
    makes  = meta.get("makes",  [])
    return render_template("index.html", cities=cities, makes=makes, meta=meta)


@app.route("/predict-price", methods=["POST"])
def predict_price():
    """Predict a fair MSRP for a given EV configuration."""
    if price_model is None:
        return jsonify({"error": "Price model not available. Run train.py first."}), 503

    data = request.get_json()
    try:
        make_avg_range = meta["make_avg_range"].get(data.get("make", ""), meta["global_avg_range"])
        model_year     = int(data.get("model_year", 2022))
        electric_range = float(data.get("electric_range", 0))
        ev_type_bev    = 1 if data.get("ev_type") == "BEV" else 0
        age            = 2024 - model_year
        range_vs_avg   = electric_range / make_avg_range if make_avg_range > 0 else 1.0

        features = [model_year, electric_range, age, range_vs_avg, ev_type_bev]
        X = price_scaler.transform([features])
        predicted_price = float(price_model.predict(X)[0])

        # compute range bracket (±10%)
        low  = round(predicted_price * 0.90, -2)
        high = round(predicted_price * 1.10, -2)

        # Compare with entered MSRP if provided
        entered_msrp = float(data.get("msrp", 0)) if data.get("msrp") else None
        deal_gap = None
        deal_gap_pct = None
        if entered_msrp and entered_msrp > 0:
            deal_gap = entered_msrp - predicted_price
            deal_gap_pct = round(deal_gap / predicted_price * 100, 1)

        return jsonify({
            "predicted_price": round(predicted_price, -2),
            "range_low": int(low),
            "range_high": int(high),
            "deal_gap": round(deal_gap, -2) if deal_gap is not None else None,
            "deal_gap_pct": deal_gap_pct,
            "mae": meta.get("price_model", {}).get("mae", None),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not trained yet. Run train.py first."}), 503

    data = request.get_json()

    try:
        # Build feature vector (must match train.py feature engineering)
        features = build_features(data)
        X = scaler.transform([features])
        prediction   = model.predict(X)[0]          # 0 = Bad deal / 1 = Good deal
        probability  = model.predict_proba(X)[0][1] # probability of being a good deal

        result = {
            "prediction":  int(prediction),
            "label":       "Good Deal ✅" if prediction == 1 else "Not a Good Deal ❌",
            "probability": round(float(probability) * 100, 1),
            "factors":     explain_factors(data, float(probability))
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/stats")
def stats():
    """Return model performance stats for the dashboard."""
    return jsonify(meta.get("performance", {}))


@app.route("/api/makes")
def api_makes():
    return jsonify(meta.get("makes", []))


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
    range_vals = df_price["electric_range"].dropna()
    range_bins = np.linspace(range_vals.min(), range_vals.max(), 20)
    range_hist, redges = np.histogram(range_vals, bins=range_bins)
    range_data = [{"bin": int(redges[i]), "count": int(range_hist[i])}
                  for i in range(len(range_hist))]

    # ── 5. Top makes ──────────────────────────────────────────────────────
    top_makes = df_price["make"].value_counts().head(10)
    makes_data = [{"make": m, "count": int(c)} for m, c in top_makes.items()]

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


# ── Helpers ─────────────────────────────────────────────────────────────────

def build_features(data: dict) -> list:
    """
    Convert form input into the feature vector the model expects.
    Must match exactly the features created in train.py.
    """
    city_avg_msrp  = meta["city_avg_msrp"].get(data.get("city", ""), meta["global_avg_msrp"])
    make_avg_range = meta["make_avg_range"].get(data.get("make", ""), meta["global_avg_range"])

    msrp         = float(data.get("msrp", 0))
    model_year   = int(data.get("model_year", 2020))
    electric_range = float(data.get("electric_range", 0))

    age          = 2024 - model_year
    price_vs_avg = msrp / city_avg_msrp if city_avg_msrp > 0 else 1.0
    range_vs_avg = electric_range / make_avg_range if make_avg_range > 0 else 1.0
    value_score  = electric_range / msrp * 10_000 if msrp > 0 else 0

    ev_type_bev  = 1 if data.get("ev_type") == "BEV" else 0

    return [
        msrp,
        model_year,
        electric_range,
        age,
        price_vs_avg,
        range_vs_avg,
        value_score,
        ev_type_bev,
    ]


def explain_factors(data: dict, prob: float) -> list:
    """Generate human-readable factors that influenced the prediction."""
    factors = []

    msrp  = float(data.get("msrp", 0))
    range_ = float(data.get("electric_range", 0))
    year  = int(data.get("model_year", 2020))
    city  = data.get("city", "")

    city_avg = meta["city_avg_msrp"].get(city, meta["global_avg_msrp"])

    if msrp < city_avg * 0.9:
        factors.append({"icon": "💰", "text": f"Price is below the {city} city average — great value!"})
    elif msrp > city_avg * 1.1:
        factors.append({"icon": "⚠️", "text": f"Price is above the {city} city average."})

    if range_ >= 250:
        factors.append({"icon": "⚡", "text": f"{range_} mi range is excellent for daily use."})
    elif range_ < 150:
        factors.append({"icon": "🔋", "text": f"{range_} mi range may limit long trips."})

    if year >= 2022:
        factors.append({"icon": "🆕", "text": "Recent model year — likely has modern features."})
    elif year < 2018:
        factors.append({"icon": "📅", "text": "Older model year — check battery health carefully."})

    if data.get("ev_type") == "BEV":
        factors.append({"icon": "🌱", "text": "Full battery electric — zero tailpipe emissions."})

    return factors


# ── Run ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True, port=5000)
