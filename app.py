from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from src.churn_model import CATEGORICAL, FEATURES, NUMERIC, make_demo_data, predict, train

st.set_page_config(page_title="Churn Risk Studio", page_icon="📉", layout="wide")
st.title("📉 Churn Risk Studio")
st.caption("Customer risk scoring and retention prioritization — decision support, not an automated decision.")
MODEL_PATH = Path("artifacts/churn_model.joblib")
if not MODEL_PATH.exists():
    with st.spinner("Preparing the demo model…"):
        data_path = Path("data/customers.csv")
        training_data = pd.read_csv(data_path) if data_path.exists() else make_demo_data()
        train(training_data, data_note=str(data_path) if data_path.exists() else "Synthetic demonstration data")
bundle = joblib.load(MODEL_PATH)

tab_score, tab_batch, tab_about = st.tabs(["Single customer", "Batch scoring", "Model & evaluation"])
with tab_score:
    left, right = st.columns(2)
    with left:
        tenure = st.slider("Tenure (months)", 1, 72, 12)
        monthly = st.number_input("Monthly charges", 18.0, 150.0, 75.0)
        tickets = st.slider("Support tickets (last 90 days)", 0, 12, 1)
        late = st.slider("Late payments (last 12 months)", 0, 3, 0)
        usage = st.slider("Usage change (%)", -80, 100, -5)
    with right:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet service", ["Fiber", "DSL", "None"])
        payment = st.selectbox("Payment method", ["Electronic check", "Credit card", "Bank transfer", "Mailed check"])
        autopay = st.selectbox("Autopay", ["Yes", "No"])
    customer = pd.DataFrame([dict(zip(FEATURES, [tenure,monthly,tickets,late,usage,contract,internet,payment,autopay]))])
    if st.button("Estimate churn risk", type="primary"):
        result = predict(bundle, customer).iloc[0]
        st.metric("Estimated churn probability", f"{result.churn_probability:.1%}")
        st.write(f"Risk band: **{result.risk_band}**")
        if result.prioritize_retention:
            st.warning("Above the validation-selected outreach threshold. Consider a retention review.")
        else:
            st.success("Below the current outreach threshold.")
        st.caption("Use this estimate with customer context and approved retention policies.")
with tab_batch:
    st.write("Upload a CSV with the model input columns. The app returns probabilities and risk bands.")
    st.code(",".join(FEATURES))
    uploaded = st.file_uploader("Customer CSV", type="csv")
    if uploaded:
        frame = pd.read_csv(uploaded)
        missing = set(FEATURES)-set(frame.columns)
        if missing:
            st.error(f"Missing required columns: {', '.join(sorted(missing))}")
        else:
            scored = pd.concat([frame, predict(bundle, frame)], axis=1)
            st.dataframe(scored.head(100), use_container_width=True)
            st.download_button("Download scored customers", scored.to_csv(index=False), "churn_scores.csv", "text/csv")
with tab_about:
    st.subheader("Held-out evaluation")
    metrics_path = Path("artifacts/metrics.json")
    metrics = __import__("json").loads(metrics_path.read_text()) if metrics_path.exists() else {}
    cols = st.columns(4)
    for col, key, label in zip(cols, ["roc_auc","pr_auc","precision","recall"], ["ROC AUC","PR AUC","Precision","Recall"]):
        col.metric(label, f"{metrics.get(key, 0):.3f}")
    st.write("A validation split selects the operating threshold by F1; the test split is held out for final metrics.")
    st.info(metrics.get("data_note", "Metrics describe the dataset used for training."))
    st.caption("Threshold and metrics are specific to this dataset. Review calibration, subgroup performance, and business costs before operational use.")
