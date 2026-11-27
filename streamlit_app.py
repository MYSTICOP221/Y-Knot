import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "fraud_model.pkl"
SCALER_PATH = BASE / "models" / "scaler.pkl"
STATS_PATH = BASE / "models" / "stats.json"
CHART_PATH = BASE / "images" / "class_distribution.png"

st.set_page_config(page_title="Y-Knot Fraud Detective", layout="wide")
st.title("Y-Knot Fraud Detective")
st.markdown("Untangling fraudulent transactions with XGBoost and Streamlit.")


@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)


@st.cache_data
def load_stats():
    with open(STATS_PATH, encoding="utf-8") as f:
        return json.load(f)


try:
    model, scaler = load_artifacts()
    stats = load_stats()
    st.sidebar.success("Model is ready")
except (OSError, ValueError, EOFError) as exc:
    st.sidebar.error("Model files are missing. Run `python train_model.py` locally, then commit the models/ folder.")
    st.caption(f"Details: {exc}")
    st.stop()

page = st.sidebar.radio("Navigation", ["Home", "Predict Transactions", "Performance", "About"])

if page == "Home":
    st.subheader("Project overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total transactions", f"{stats['total_transactions']:,}")
    c2.metric("Fraud cases", f"{stats['fraud_cases']:,}")
    c3.metric("Fraud rate", f"{stats['fraud_rate_pct']:.4f}%")
    if CHART_PATH.exists():
        st.image(str(CHART_PATH), caption="Fraud vs non-fraud distribution")

elif page == "Predict Transactions":
    st.subheader("Batch fraud detection")
    st.write(
        "Upload a CSV with the same columns as the training data: `Time`, `V1` to `V28`, and `Amount`, "
        "in that order. An optional `Class` column is ignored. Each row gets a fraud probability."
    )
    uploaded_file = st.file_uploader("Upload transactions CSV", type="csv")

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write("Data preview")
        st.dataframe(df.head())

        if st.button("Run fraud detection", type="primary"):
            features = df.drop(columns=["Class"], errors="ignore")
            expected = scaler.n_features_in_
            if features.shape[1] != expected:
                st.error(f"Expected {expected} feature columns but found {features.shape[1]}. "
                         "Check that the file matches the training columns.")
            else:
                scaled = scaler.transform(features)
                probabilities = model.predict_proba(scaled)[:, 1]
                df["Fraud_Predicted"] = (probabilities >= stats["decision_threshold"]).astype(int)
                df["Fraud_Probability"] = (probabilities * 100).round(2)
                st.success(f"Analysed {len(df):,} transactions")
                st.dataframe(df)
                st.download_button("Download predictions", df.to_csv(index=False),
                                   "fraud_predictions.csv", "text/csv")

elif page == "Performance":
    st.subheader("Model performance (held-out test set)")
    m = stats["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC", f"{m['roc_auc']:.4f}")
    c2.metric("Precision", f"{m['precision']:.4f}")
    c3.metric("Recall", f"{m['recall']:.4f}")
    c4.metric("F1 score", f"{m['f1']:.4f}")
    st.caption(f"Evaluated on {stats['test_transactions']:,} transactions the model did not see during training, "
               f"using a {stats['decision_threshold']} decision threshold.")
    st.markdown(
        f"""
| | Predicted legitimate | Predicted fraud |
|---|---|---|
| **Actually legitimate** | {m['true_negatives']:,} | {m['false_positives']:,} |
| **Actually fraud** | {m['false_negatives']:,} | {m['true_positives']:,} |
"""
    )
    st.write("Precision and recall are the key measures for fraud, because the data is highly imbalanced. "
             "Accuracy alone would look high even for a model that misses most fraud.")

elif page == "About":
    st.markdown(
        """
### Y-Knot Fraud Detective

An end-to-end machine learning project for credit card fraud detection.

- Handles severe class imbalance with XGBoost's `scale_pos_weight`
- Batch prediction with downloadable results
- Interactive Streamlit dashboard

Author: Midhun Krishna
"""
    )
