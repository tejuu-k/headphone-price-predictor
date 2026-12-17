# Headphone Price Predictor

An end-to-end machine learning project that estimates the retail price of headphones
from their specifications, without using price as a feature.

**Live demo:** *(deploy link here — update after Render deployment)*  
**API docs:** *(backend URL)/docs*

---

## What it does

Given a headphone's specifications — brand, form factor, connectivity, noise cancellation,
battery life, driver size, and so on — the model returns a predicted price in Indian Rupees,
a price range, a category (Budget / Mid-range / Premium / Ultra-premium), and a confidence level.

---

## Project structure

```
headphone-price-predictor/
├── data/
│   ├── raw/headphones.csv          # 522 real headphone products
│   └── README.md                   # Dataset documentation
├── src/
│   ├── preprocessing.py            # Cleaning and train/test split
│   ├── feature_engineering.py      # Derived features (no target leakage)
│   ├── train.py                    # 5-model training with cross-validation
│   ├── evaluate.py                 # Per-model evaluation and plots
│   ├── evaluate_extended.py        # RF vs GB vs XGBoost comparison
│   └── predict.py                  # Inference entry point
├── backend/
│   ├── main.py                     # FastAPI application
│   └── schemas.py                  # Pydantic request/response models
├── app/
│   ├── dashboard.py                # Streamlit dashboard
│   └── components/                 # Reusable chart and form components
├── models/                         # Saved artefacts (generated during build)
├── tests/                          # 29 pytest tests
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── render.yaml
└── .github/workflows/ci.yml
```

---

## Dataset

- **Source:** Manually compiled from Amazon.in, Flipkart, and brand websites (late 2024),
  based on the Kaggle CC0 dataset ["Headphone Specs – Flipkart"](https://www.kaggle.com/datasets/midhundasl/headphone-specs-flipkart) by Midhun Dasl.
- **Size:** 522 products across 46 brands.
- **Price range:** INR 249 – 89,990.
- **Licence:** CC0 (Public Domain). See [DATA_LICENCE.md](DATA_LICENCE.md).

---

## Model and evaluation

Five models were trained with 5-fold cross-validation on the training set (417 samples).
The three ensemble models were then evaluated on a held-out test set (105 samples).

### Cross-validation results (training set, 5-fold)

| Model             | CV R²  | CV RMSE (INR) |
|-------------------|--------|---------------|
| Linear Regression | 0.456  | 6,909         |
| Decision Tree     | 0.349  | 7,028         |
| Random Forest     | 0.687  | 5,299         |
| Gradient Boosting | 0.643  | 5,518         |
| XGBoost           | 0.578  | 5,852         |

### Held-out test set results (105 samples)

| Model             | Test R² | Test MAE (INR) | Test RMSE (INR) | MAPE  |
|-------------------|---------|----------------|-----------------|-------|
| Random Forest     | 0.798   | 1,835          | 3,455           | 23.7% |
| Gradient Boosting | 0.820   | 1,848          | 3,264           | 24.1% |
| **XGBoost**       | **0.829** | **1,775**    | **3,181**       | **21.7%** |

**XGBoost was selected as the best model based on its test-set R².**

### Methodology note

The same held-out test set was used both to compare the three models and to report
final metrics. Because the best model was chosen by looking at test-set performance,
the reported metrics are **slightly optimistic** — they are not a fully unbiased
estimate of generalisation error. A truly unbiased estimate would require a separate
validation set or nested cross-validation, which is not practical at this dataset
size (522 samples). The reported metrics should be read as: *"XGBoost had the best
test-set performance among these three candidates"*, not as an independent evaluation
of a pre-specified model.

---

## Running locally

**Requirements:** Python 3.11+

```bash
# 1. Clone
git clone https://github.com/tejuu-k/headphone-price-predictor.git
cd headphone-price-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start backend (auto-trains if model missing)
python start_local.py

# 4. In a second terminal, start the frontend
streamlit run app/dashboard.py
```

Backend: http://localhost:8000/docs  
Frontend: http://localhost:8501

---

## Running with Docker

```bash
docker-compose up --build
```

Backend: http://localhost:8000  
Frontend: http://localhost:8501

---

## Deploying to Render

The `render.yaml` file defines both services. Connect your GitHub repo to Render
and select "Blueprint" deployment. See the deployment instructions in the project
for the manual step of setting `BACKEND_URL` on the frontend service after the
backend's public URL is known.

> **Note:** Render's free tier uses ephemeral storage. The prediction history
> (SQLite at `/tmp/`) is cleared on every restart. This is acceptable for a demo.

---

## Running tests

```bash
python -m pytest tests/ -v
```

29 tests covering preprocessing, model artefacts, prediction inference, and all API endpoints.

---

## Licence

Code: [MIT](LICENSE)  
Data: CC0 — see [DATA_LICENCE.md](DATA_LICENCE.md)
