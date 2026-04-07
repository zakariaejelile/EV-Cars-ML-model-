# ⚡ EV Deal Predictor

A machine learning project that predicts whether an electric vehicle is a **good deal** based on price, range, model year, and your city.

---

## 📁 Project Structure

```
ev_deal_predictor/
├── app.py              ← Flask web server (run this to start the UI)
├── train.py            ← ML pipeline: load → clean → engineer → train → save
├── explore.py          ← EDA: prints stats + saves charts to notebooks/charts/
├── requirements.txt    ← Python dependencies
│
├── data/
│   └── ev_data.csv     ← ⬅️  PUT YOUR KAGGLE CSV HERE
│
├── models/             ← Auto-created by train.py
│   ├── ev_deal_model.pkl
│   ├── scaler.pkl
│   └── model_meta.json
│
├── templates/
│   └── index.html      ← Web interface template
│
├── static/
│   ├── css/style.css
│   └── js/main.js
│
└── notebooks/
    └── charts/         ← EDA charts saved here by explore.py
```

---

## 🚀 Quick Start

### 1. Get the Dataset

Go to Kaggle and download the **Electric Vehicle Population Data** dataset:

> https://www.kaggle.com/datasets/ratikkakkar/electric-vehicle-population-data

Download the CSV and rename it to `ev_data.csv`, then place it in the `data/` folder.

---

### 2. Install Dependencies

```bash
# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install packages
pip install -r requirements.txt
```

---

### 3. Explore the Data (optional but recommended)

```bash
python explore.py
```

This prints dataset stats and saves charts to `notebooks/charts/`.

---

### 4. Train the Model

```bash
python train.py
```

This will:
- Load and clean `data/ev_data.csv`
- Engineer features (price vs city avg, range vs brand avg, etc.)
- Label vehicles as "good deal" using a scoring heuristic
- Train a Random Forest classifier
- Save the model to `models/`

Expected output:
```
📂  Loading data from: data/ev_data.csv
🧹  Cleaning data...
⚙️   Engineering features...
🏷️   Creating 'Good Deal' labels...
🤖  Training model...

📊  Results:
    Accuracy  : 0.87
    ROC-AUC   : 0.93
    CV (5-fold): 0.86 ± 0.01
```

---

### 5. Run the Web App

```bash
python app.py
```

Open your browser at: **http://localhost:5000**

---

## 🤖 How the ML Works

### Label Definition
A vehicle is labelled a **"Good Deal"** if it meets 3+ of these criteria:
1. Price is **below** the city median MSRP
2. Electric range is **above** the brand's median range
3. Value score (miles per $10,000) is **above** the global median
4. Vehicle age is **4 years or less**
5. It's a **BEV** (full battery electric, not plug-in hybrid)

### Features Used
| Feature | Description |
|---|---|
| `base_msrp` | Listed price |
| `model_year` | Year of manufacture |
| `electric_range` | Range in miles |
| `age` | 2024 - model_year |
| `price_vs_avg` | MSRP / city median MSRP |
| `range_vs_avg` | Range / brand median range |
| `value_score` | Range / MSRP × 10,000 |
| `ev_type_bev` | 1 if BEV, 0 if PHEV |

### Model
- **Algorithm**: Random Forest Classifier (200 trees)
- **Scaling**: StandardScaler
- **Validation**: 80/20 split + 5-fold cross-validation

---

## 🎛️ Customizing the Model

### Change the "good deal" thresholds
Edit `train.py` → `create_labels()` function. Adjust the criteria or the minimum score (currently 3).

### Try a different algorithm
In `train.py` → `train_model()`, swap `RandomForestClassifier` for:
```python
from sklearn.ensemble import GradientBoostingClassifier
clf = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1)
```

### Use a different CSV path
```bash
python train.py --data /path/to/your/file.csv
```

---

## 📊 Web Interface

The web app lets you:
- Select a **city** from the dataset
- Select an EV **make** (brand)
- Enter **model year**, **MSRP**, **range**, and **EV type**
- Get a prediction with a **confidence score** and **explanatory factors**
- View **model performance stats** (accuracy, ROC-AUC, feature importances)

---

## 📦 Dependencies

| Package | Version | Purpose |
|---|---|---|
| Flask | ≥3.0 | Web server |
| pandas | ≥2.0 | Data manipulation |
| scikit-learn | ≥1.4 | ML algorithms |
| numpy | ≥1.24 | Numerical ops |
| matplotlib | ≥3.7 | EDA charts |

---

## 💡 Ideas to Extend

- Add **XGBoost** or **LightGBM** and compare
- Add a **SHAP explainability** panel
- Add **price prediction** (regression) alongside classification
- Add **model comparison** page (RF vs GBM vs Logistic)
- Deploy to **Heroku** or **Render** (free tier)

---

*Dataset: Electric Vehicle Population Data — Kaggle*
