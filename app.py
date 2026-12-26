import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model

FEATURE_COLS = ["study_hours", "attendance_pct", "internal_marks"]

st.set_page_config(page_title="Student Result Predictor (ANN)", page_icon="🎓")
st.title("Student Result Predictor (ANN)")
st.caption("Enter academic metrics to estimate Pass/Fail probability.")


@st.cache_resource
def load_artifacts():
    model = load_model("student_ann_model.keras")
    scaler = joblib.load("student_scaler.joblib")
    return model, scaler


model, scaler = load_artifacts()

col1, col2, col3 = st.columns(3)
with col1:
    study_hours = st.number_input("Study Hours / Day", min_value=0.0, max_value=16.0, value=5.5, step=0.5)
with col2:
    attendance_pct = st.number_input("Attendance (%)", min_value=0.0, max_value=100.0, value=85.0, step=1.0)
with col3:
    internal_marks = st.number_input("Internal Marks", min_value=0.0, max_value=100.0, value=78.0, step=1.0)

threshold = st.slider("Decision Threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05)

if st.button("Predict Result", type="primary"):
    input_df = pd.DataFrame(
        [[study_hours, attendance_pct, internal_marks]],
        columns=FEATURE_COLS,
    )
    scaled_input = scaler.transform(input_df)
    prob = float(model.predict(scaled_input, verbose=0)[0][0])
    label = "Pass" if prob >= threshold else "Fail"

    st.metric("Predicted Outcome", label)
    st.progress(min(max(prob, 0.0), 1.0), text=f"Pass Probability: {prob:.2%}")

st.divider()
st.subheader("Batch Prediction (CSV)")
uploaded = st.file_uploader("Upload CSV with study_hours, attendance_pct, internal_marks", type="csv")
if uploaded is not None:
    batch_df = pd.read_csv(uploaded)
    missing = [c for c in FEATURE_COLS if c not in batch_df.columns]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
    else:
        scaled_batch = scaler.transform(batch_df[FEATURE_COLS])
        probs = model.predict(scaled_batch, verbose=0).ravel()
        batch_df["pass_probability"] = np.round(probs, 4)
        batch_df["predicted_result"] = np.where(probs >= threshold, "Pass", "Fail")
        st.dataframe(batch_df, use_container_width=True)
