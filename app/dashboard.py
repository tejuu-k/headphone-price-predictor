"""
Headphone Price Predictor — Streamlit Dashboard
Run: streamlit run app/dashboard.py
"""

import os
import sys
import io
import json
import requests
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

BACKEND_URL = (
    st.secrets.get("BACKEND_URL", None)          # Streamlit Community Cloud secrets
    or os.environ.get("BACKEND_URL", None)        # Render / Docker env var
    or "http://localhost:8000"                     # local development fallback
)
DATA_PATH = os.path.join(ROOT, "data", "raw", "headphones.csv")
MODELS_DIR = os.path.join(ROOT, "models")
CSS_PATH = os.path.join(ROOT, "app", "styles", "custom.css")

st.set_page_config(
    page_title="🎧 Headphone Price Predictor",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load custom CSS
if os.path.exists(CSS_PATH):
    with open(CSS_PATH) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎧 Navigation")
    page = st.radio(
        "Go to",
        ["🏠 Home", "🔮 Price Prediction", "📊 EDA", "🤖 Model Performance",
         "📂 Batch Prediction", "📋 Prediction History"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Backend:** " + BACKEND_URL)
    # API health indicator
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=3)
        if resp.status_code == 200 and resp.json().get("model_loaded"):
            st.success("✅ API Online + Model Loaded")
        else:
            st.warning("⚠️ API Online — Model not loaded")
    except Exception:
        st.error("❌ API Offline")


# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_data
def load_dataset():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        # Fill noise_cancellation NaN — these mean "None" (no noise cancellation)
        if "noise_cancellation" in df.columns:
            df["noise_cancellation"] = df["noise_cancellation"].fillna("None")
        return df
    return pd.DataFrame()


def get_model_info():
    try:
        r = requests.get(f"{BACKEND_URL}/model-info", timeout=5)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    # Fallback: read local file
    p = os.path.join(MODELS_DIR, "model_metrics.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


# ══════════════════════════════════════════════════════════════════════════════
# A — HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("""
        <div class="main-header">
            <h1>🎧 Headphone Price Predictor</h1>
            <p style="color:#ccc;font-size:1.1rem;margin-top:0.5rem;">
                ML-powered price estimation from headphone specifications
            </p>
        </div>
    """, unsafe_allow_html=True)

    df = load_dataset()
    model_info = get_model_info()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Products", len(df) if not df.empty else "—")
    with c2:
        avg = f"INR {df['price_inr'].mean():,.0f}" if not df.empty else "—"
        st.metric("Avg Price", avg)
    with c3:
        r2 = f"{model_info['r2']:.4f}" if model_info else "Not trained"
        st.metric("Model R2", r2)
    with c4:
        try:
            requests.get(f"{BACKEND_URL}/health", timeout=2)
            st.metric("API Status", "Online")
        except Exception:
            st.metric("API Status", "Offline")

    st.markdown("---")
    col_l, col_r = st.columns([2, 1])
    with col_l:
        st.markdown("""
        ### About This Project
        This application predicts the **estimated market price of headphones** in Indian Rupees (₹)
        based on product specifications — without using price as an input.

        **What you can do:**
        - 🔮 Get instant price predictions from specs
        - 📊 Explore the full dataset with interactive charts
        - 🤖 Inspect model performance and feature importances
        - 📂 Upload CSV files for batch predictions
        - 📋 Review prediction history

        **Dataset:** ~500 real headphone products from Indian e-commerce platforms.  
        **Model:** XGBoost / Gradient Boosting ensemble trained with 5-fold cross-validation.  
        **No target leakage** — price is never used as a feature.
        """)
    with col_r:
        if not df.empty:
            st.markdown("### Dataset Summary")
            st.dataframe(pd.DataFrame({
                "Stat": ["Products", "Brands", "Price Min (INR)", "Price Max (INR)", "Avg Rating"],
                "Value": [
                    len(df),
                    df["brand"].nunique(),
                    f"{df['price_inr'].min():,}",
                    f"{df['price_inr'].max():,}",
                    f"{df['rating'].mean():.2f}",
                ]
            }), hide_index=True, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# B — PRICE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Price Prediction":
    st.title("🔮 Predict Headphone Price")
    st.caption("Fill in the specifications and click **Predict Price** to get an estimate.")

    from app.components.prediction_form import render_prediction_form
    from app.components.charts import feature_importance_chart

    form_data = render_prediction_form()

    if form_data:
        with st.spinner("Contacting prediction API…"):
            try:
                resp = requests.post(f"{BACKEND_URL}/predict", json=form_data, timeout=10)
                if resp.status_code == 200:
                    result = resp.json()
                    pred = result["predicted_price"]
                    low = result["price_range_low"]
                    high = result["price_range_high"]
                    cat = result["price_category"]
                    conf = result["confidence"]
                    unc = result["uncertainty_pct"]

                    st.success("✅ Prediction complete!")

                    r1, r2, r3 = st.columns(3)
                    with r1:
                        st.markdown(f"""
                        <div class="price-card">
                            <div class="price-label">Predicted Price</div>
                            <div class="price-value">₹{pred:,.0f}</div>
                            <div class="price-range">Range: ₹{low:,.0f} – ₹{high:,.0f}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    with r2:
                        badge_map = {
                            "Budget": "badge-budget", "Mid-range": "badge-mid",
                            "Premium": "badge-premium", "Ultra-premium": "badge-ultra"
                        }
                        badge_cls = badge_map.get(cat, "badge-mid")
                        conf_cls = f"confidence-{conf.lower()}"
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="label">Price Category</div>
                            <span class="badge {badge_cls}">{cat}</span>
                            <br/><br/>
                            <div class="label">Confidence</div>
                            <span class="{conf_cls}">{conf}</span>
                            <br/>
                            <small>Uncertainty: ±{unc:.1f}%</small>
                        </div>
                        """, unsafe_allow_html=True)
                    with r3:
                        st.markdown("""
                        <div class="metric-card">
                            <div class="label">Confidence Explanation</div>
                        """, unsafe_allow_html=True)
                        if conf == "High":
                            st.info("**High confidence**: The model's average error is less than 15% of the predicted price.")
                        elif conf == "Medium":
                            st.warning("**Medium confidence**: Error is 15–30% of predicted price. Use as a rough estimate.")
                        else:
                            st.error("**Low confidence**: Error exceeds 30%. This spec combination is unusual in the training data.")
                        st.markdown("</div>", unsafe_allow_html=True)

                    # Feature contributions
                    top_features = result.get("top_features", [])
                    if top_features:
                        st.markdown("### 🔍 Top Contributing Features")
                        feats = [f["feature"] for f in top_features[:10]]
                        imps = [f["importance"] for f in top_features[:10]]
                        st.plotly_chart(feature_importance_chart(feats, imps), use_container_width=True)

                elif resp.status_code == 503:
                    st.error("⚠️ Model not available. Train the model first by running `python src/train.py`.")
                else:
                    st.error(f"API error {resp.status_code}: {resp.text}")

            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot reach the backend API. Start it with: `uvicorn backend.main:app --reload`")
            except Exception as e:
                st.error(f"Unexpected error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# C — EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")
    df = load_dataset()

    if df.empty:
        st.error("Dataset not found.")
        st.stop()

    from app.components.charts import (
        price_distribution_chart, brand_price_chart, connectivity_price_chart,
        form_factor_price_chart, noise_cancellation_price_chart,
        rating_vs_price_chart, battery_vs_price_chart, correlation_heatmap,
    )

    # Dataset overview
    with st.expander("📋 Dataset Overview", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", df.shape[0])
        c2.metric("Columns", df.shape[1])
        c3.metric("Brands", df["brand"].nunique())
        c4.metric("Missing Values", df.isnull().sum().sum())
        st.dataframe(df.describe(), use_container_width=True)

    with st.expander("🔍 Missing Values"):
        missing = df.isnull().sum().reset_index()
        missing.columns = ["Column", "Missing Count"]
        st.dataframe(missing, hide_index=True, use_container_width=True)

    st.markdown("---")
    st.subheader("Price Analysis")
    st.plotly_chart(price_distribution_chart(df), use_container_width=True)
    st.plotly_chart(brand_price_chart(df), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(connectivity_price_chart(df), use_container_width=True)
        st.plotly_chart(noise_cancellation_price_chart(df), use_container_width=True)
    with col2:
        st.plotly_chart(form_factor_price_chart(df), use_container_width=True)
        st.plotly_chart(rating_vs_price_chart(df), use_container_width=True)

    st.plotly_chart(battery_vs_price_chart(df), use_container_width=True)
    st.plotly_chart(correlation_heatmap(df), use_container_width=True)

    st.markdown("### Raw Data")
    st.dataframe(df, use_container_width=True, height=400)


# ══════════════════════════════════════════════════════════════════════════════
# D — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.title("🤖 Model Performance")
    model_info = get_model_info()

    if model_info is None:
        st.warning("Model not trained yet. Run `python src/train.py` to train.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R2", f"{model_info.get('r2', 0):.4f}")
    c2.metric("MAE (INR)", f"{model_info.get('mae', 0):,.0f}")
    c3.metric("RMSE (INR)", f"{model_info.get('rmse', 0):,.0f}")
    mape = model_info.get('mape')
    c4.metric("MAPE", f"{mape:.2f}%" if mape else "—")

    st.info(f"**Best model:** {model_info.get('model_name', 'Unknown')} | "
            f"**Features used:** {model_info.get('feature_count', '—')} | "
            f"**Test samples:** 105")

    # Test-set model comparison (RF vs GB vs XGBoost)
    all_models_path = os.path.join(MODELS_DIR, "all_models_report.json")
    if os.path.exists(all_models_path):
        with open(all_models_path) as f:
            all_metrics = json.load(f)
        st.markdown("### Three-Model Comparison — Held-Out Test Set")
        all_df = pd.DataFrame(all_metrics)[["name", "r2", "mae", "rmse", "mape"]]
        all_df.columns = ["Model", "R2", "MAE (INR)", "RMSE (INR)", "MAPE (%)"]
        all_df = all_df.set_index("Model")
        st.dataframe(all_df.style.format({
            "R2": "{:.4f}", "MAE (INR)": "{:,.0f}",
            "RMSE (INR)": "{:,.0f}", "MAPE (%)": "{:.2f}"
        }), use_container_width=True)
        from app.components.charts import all_models_test_chart
        st.plotly_chart(all_models_test_chart(all_metrics), use_container_width=True)

    # CV-based comparison from train.py
    comp_path = os.path.join(MODELS_DIR, "model_comparison.csv")
    if os.path.exists(comp_path):
        comp_df = pd.read_csv(comp_path)
        st.markdown("### Cross-Validation Comparison (5-fold)")
        st.dataframe(comp_df, use_container_width=True)
        from app.components.charts import model_comparison_chart
        st.plotly_chart(model_comparison_chart(comp_df.to_dict("records")), use_container_width=True)

    st.markdown("### Visualizations")
    col1, col2 = st.columns(2)
    with col1:
        img_path = os.path.join(MODELS_DIR, "actual_vs_predicted.png")
        if os.path.exists(img_path):
            st.image(img_path, caption="Actual vs Predicted — XGBoost (Best Model)")
        img_path2 = os.path.join(MODELS_DIR, "all_actual_vs_predicted.png")
        if os.path.exists(img_path2):
            st.image(img_path2, caption="All Models — Actual vs Predicted")
    with col2:
        img_path = os.path.join(MODELS_DIR, "feature_importance.png")
        if os.path.exists(img_path):
            st.image(img_path, caption="Top 20 Feature Importances (XGBoost)")

    res_path = os.path.join(MODELS_DIR, "residuals.png")
    if os.path.exists(res_path):
        st.image(res_path, caption="Residual Analysis — XGBoost")

    comp_img = os.path.join(MODELS_DIR, "model_comparison.png")
    if os.path.exists(comp_img):
        st.image(comp_img, caption="Model Comparison — MAE / RMSE / R2")


# ══════════════════════════════════════════════════════════════════════════════
# E — BATCH PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📂 Batch Prediction":
    st.title("📂 Batch Price Prediction")
    st.markdown("""
    Upload a CSV file with headphone specifications to get predictions for multiple products.

    **Required columns:** `brand`, `rating`, `num_reviews`, `battery_hours`, `connectivity`,
    `form_factor`, `noise_cancellation`, `has_mic`, `bluetooth_version`, `water_resistant`,
    `driver_size_mm`, `charging_type`, `warranty_years`
    """)

    REQUIRED_COLS = [
        "brand", "rating", "num_reviews", "battery_hours", "connectivity",
        "form_factor", "noise_cancellation", "has_mic", "bluetooth_version",
        "water_resistant", "driver_size_mm", "charging_type", "warranty_years",
    ]

    # Template download
    template_df = pd.DataFrame([{
        "brand": "Sony", "rating": 4.3, "num_reviews": 15000, "battery_hours": 30,
        "connectivity": "Bluetooth", "form_factor": "Over-ear", "noise_cancellation": "ANC",
        "has_mic": True, "bluetooth_version": 5.0, "water_resistant": False,
        "driver_size_mm": 40.0, "charging_type": "USB-C", "warranty_years": 1,
    }])
    st.download_button(
        "⬇️ Download Template CSV",
        template_df.to_csv(index=False),
        "batch_template.csv",
        "text/csv",
    )

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        try:
            upload_df = pd.read_csv(uploaded)
            missing_cols = [c for c in REQUIRED_COLS if c not in upload_df.columns]
            if missing_cols:
                st.error(f"Missing columns: {missing_cols}")
            else:
                st.success(f"Loaded {len(upload_df)} records.")
                st.dataframe(upload_df.head(), use_container_width=True)

                if st.button("🚀 Run Batch Prediction"):
                    with st.spinner("Running predictions…"):
                        records = upload_df[REQUIRED_COLS].to_dict("records")
                        payload = {"records": records}
                        try:
                            resp = requests.post(
                                f"{BACKEND_URL}/predict/batch",
                                json=payload, timeout=60,
                            )
                            if resp.status_code == 200:
                                data = resp.json()
                                st.success(f"✅ {data['successful']}/{data['total']} predictions successful.")
                                rows = []
                                for item in data["results"]:
                                    if item["status"] == "ok":
                                        row = {**item["input"], **item["prediction"]}
                                    else:
                                        row = {**item["input"], "error": item.get("error", "")}
                                    rows.append(row)
                                result_df = pd.DataFrame(rows)
                                st.dataframe(result_df, use_container_width=True)
                                st.download_button(
                                    "⬇️ Download Results",
                                    result_df.to_csv(index=False),
                                    "batch_predictions.csv",
                                    "text/csv",
                                )
                            else:
                                st.error(f"API error: {resp.text}")
                        except requests.exceptions.ConnectionError:
                            st.error("❌ Cannot reach API.")
        except Exception as e:
            st.error(f"Error reading file: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# F — PREDICTION HISTORY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Prediction History":
    st.title("📋 Prediction History")

    col1, col2 = st.columns([6, 1])
    with col2:
        if st.button("🔄 Refresh"):
            st.rerun()

    try:
        resp = requests.get(f"{BACKEND_URL}/prediction-history?limit=100", timeout=5)
        if resp.status_code == 200:
            history = resp.json()
            if history:
                hist_df = pd.DataFrame(history)
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Records", len(hist_df))
                c2.metric("Avg Predicted Price",
                          f"INR {hist_df['predicted_price'].mean():,.0f}")
                c3.metric("Most Common Category",
                          hist_df["price_category"].mode()[0] if "price_category" in hist_df.columns else "—")

                st.dataframe(hist_df, use_container_width=True, height=400)

                st.download_button(
                    "⬇️ Download History",
                    hist_df.to_csv(index=False),
                    "prediction_history.csv",
                    "text/csv",
                )
            else:
                st.info("No predictions recorded yet. Make some predictions first!")
        else:
            st.error(f"API error: {resp.status_code}")
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot reach API.")
    except Exception as e:
        st.error(f"Error: {e}")
