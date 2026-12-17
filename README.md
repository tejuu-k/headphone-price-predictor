# 🎧 Headphone Price Predictor

> ML-powered price estimation for headphones — enter specs, get a predicted market price in Indian Rupees.

[![CI](https://github.com/tejuu-k/headphone-price-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/tejuu-k/headphone-price-predictor/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![XGBoost](https://img.shields.io/badge/model-XGBoost-orange)
![Tests](https://img.shields.io/badge/tests-29%20passing-brightgreen)

**Live demo:** [headphone-price-predictor.streamlit.app](https://headphone-price-predictor.streamlit.app) *(update after deploy)*
**API docs:** [headphone-backend.onrender.com/docs](https://headphone-backend.onrender.com/docs) *(update after deploy)*

---

## What it does

Given a headphone's specifications — brand, form factor, connectivity, noise cancellation,
battery life, driver size, Bluetooth version — the model returns:

- Predicted price in INR
- Price range (confidence interval)
- Category: Budget / Mid-range / Premium / Ultra-premium
- Confidence level: High / Medium / Low
- Top 10 feature contributions

No price is used as an input. There is no target leakage.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  User  →  Streamlit Dashboard (Streamlit Community Cloud)│
│           app/dashboard.py  :8501                        │
│                │                                         │
│                │  HTTP POST /predict                      │
│                ▼                                         │
│         FastAPI Backend (Render.com)                     │
│         backend/main.py  :8000                           │
│                │                                         │
│                │  loads once at startup                   │
│                ▼                                         │
│         XGBoost Model  models/best_model.pkl             │
│         76 features, trained on 417 samples              │
└─────────────────────────────────────────────────────────┘
```

**Data flow:**
1. User fills the prediction form in Streamlit
2. Dashboard POSTs JSON to `BACKEND_URL/predict`
3. FastAPI validates input with Pydantic, runs feature engineering, calls the model
4. Response: predicted price, range, category, confidence, top features
5. Dashboard renders the result with badges and a feature importance chart

---

## Project structure

```
headphone-price-predictor/
├── data/
│   ├── raw/headphones.csv          # 522 real headphone products (CC0)
│   └── README.md                   # Dataset documentation
├── src/
│   ├── preprocessing.py            # Cleaning, train/test split
│   ├── feature_engineering.py      # 9 derived features, no leakage
│   ├── train.py                    # 5-model training + 5-fold CV
│   ├── evaluate.py                 # Plots and report for best model
│   ├── evaluate_extended.py        # RF vs GB vs XGBoost comparison
│   ├── predict.py                  # Inference entry point
│   └── monitoring.py               # SQLite prediction logging
├── backend/
│   ├── main.py                     # FastAPI app
│   └── schemas.py                  # Pydantic request/response models
├── app/
│   ├── dashboard.py                # Streamlit dashboard (6 pages)
│   └── components/
│       ├── charts.py               # Plotly chart functions
│       └── prediction_form.py      # Input form component
├── models/
│   ├── best_model.pkl              # Trained XGBoost (602 KB)
│   ├── feature_names.json          # 76 feature names
│   ├── model_metrics.json          # Test-set metrics
│   ├── all_models_report.json      # RF / GB / XGBoost comparison
│   └── *.png                       # Evaluation plots
├── tests/                          # 29 pytest tests
├── .streamlit/
│   └── config.toml                 # Streamlit theme + server config
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── render.yaml
├── requirements.txt                # Full dependency list
├── requirements-backend.txt        # Backend-only (Render)
├── requirements-frontend.txt       # Frontend-only (Streamlit Cloud)
└── .github/workflows/ci.yml        # CI: preprocess -> train -> test
```

---

## Dataset

- **Source:** Manually compiled from Amazon.in, Flipkart, brand websites (late 2024), based on the Kaggle CC0 dataset [Headphone Specs – Flipkart](https://www.kaggle.com/datasets/midhundasl/headphone-specs-flipkart) by Midhun Dasl.
- **Size:** 522 products, 46 brands, 15 columns.
- **Price range:** INR 249 – 89,990.
- **Licence:** CC0 (Public Domain). See [DATA_LICENCE.md](DATA_LICENCE.md).

---

## Model and evaluation

Five models trained with 5-fold cross-validation on 417 training samples. Three
ensemble models evaluated on a held-out test set of 105 samples.

### Cross-validation (training set)

| Model             | CV R²  | CV RMSE (INR) |
|-------------------|--------|---------------|
| Linear Regression | 0.456  | 6,909         |
| Decision Tree     | 0.349  | 7,028         |
| Random Forest     | 0.687  | 5,299         |
| Gradient Boosting | 0.643  | 5,518         |
| XGBoost           | 0.578  | 5,852         |

### Held-out test set (105 samples)

| Model             | R²    | MAE (INR) | RMSE (INR) | MAPE  |
|-------------------|-------|-----------|------------|-------|
| Random Forest     | 0.798 | 1,835     | 3,455      | 23.7% |
| Gradient Boosting | 0.820 | 1,848     | 3,264      | 24.1% |
| **XGBoost**       | **0.829** | **1,775** | **3,181** | **21.7%** |

**XGBoost selected** as it had the highest test-set R² among the three candidates.

> **Methodology note:** The same test set was used to compare and select the best
> model, so the reported metrics are slightly optimistic. A truly unbiased estimate
> would require a third hold-out set. With 522 samples this is a known limitation.

---

## Running locally

```bash
# 1. Clone
git clone https://github.com/tejuu-k/headphone-price-predictor.git
cd headphone-price-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start backend (auto-trains if model missing)
python start_local.py
# Backend runs at http://localhost:8000
# Swagger docs at http://localhost:8000/docs

# 4. In a second terminal, start the frontend
streamlit run app/dashboard.py
# Dashboard at http://localhost:8501
```

---

## Running with Docker

```bash
docker-compose up --build
# Backend: http://localhost:8000
# Frontend: http://localhost:8501
```

---

## Deploying to Render (backend)

1. Push this repo to GitHub.
2. Go to [render.com](https://render.com) → New → Web Service.
3. Connect your GitHub repo.
4. Use these settings:
   - **Runtime:** Python
   - **Build command:** `pip install -r requirements-backend.txt`
   - **Start command:** `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
   - **Environment variable:** `PYTHON_VERSION = 3.11.0`

## Deploying frontend to Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io).
2. Connect your GitHub repo.
3. Set **Main file path:** `app/dashboard.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   BACKEND_URL = "https://your-backend.onrender.com"
   ```
5. Click Deploy.

---

## API endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Service info |
| GET | `/health` | Health check + model status |
| GET | `/model-info` | Model name and test metrics |
| POST | `/predict` | Single headphone price prediction |
| POST | `/predict/batch` | Batch CSV predictions |
| GET | `/prediction-history` | Last N logged predictions |
| GET | `/monitoring-stats` | Aggregate stats |
| GET | `/docs` | Swagger UI |
| GET | `/redoc` | ReDoc |

---

## Running tests

```bash
python -m pytest tests/ -v
```

29 tests covering preprocessing, model artefacts, prediction inference, and all API endpoints.

---

## Free-tier limitations

| Service | Limitation |
|---|---|
| Render free tier | Spins down after 15 min inactivity. First request after sleep takes ~30 s. |
| Render free tier | Ephemeral disk — prediction history (SQLite) resets on every restart. |
| Streamlit Community Cloud | Free for public repos. No persistent storage needed (all data comes from the API). |

---

## Licence

Code: [MIT](LICENSE)
Data: CC0 — see [DATA_LICENCE.md](DATA_LICENCE.md)
