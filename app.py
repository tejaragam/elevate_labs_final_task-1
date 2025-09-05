# app.py
"""
Streamlit app for Fake News Detector — Modern, professional clean UI
"""

import streamlit as st
import pandas as pd
import os
from joblib import load
from utils.preprocessing import clean_text, get_label_name

# Page config
st.set_page_config(
    page_title="📰 Fake News Detector",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown(
    """
    <style>
    /* Global App */
    .stApp {
        background: linear-gradient(to bottom, #f9fafb, #ffffff);
        font-family: 'Segoe UI', Roboto, sans-serif;
        color: #111827;
    }
    /* Headings */
    h1, h2, h3, h4 {
        color: #0f172a;
        font-weight: 600;
    }
    /* Cards */
    .card {
        background: #ffffff;
        border-radius: 14px;
        padding: 22px;
        margin-bottom: 18px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.06);
    }
    /* Prediction result card */
    .result-card {
        border-radius: 12px;
        padding: 18px;
        background: #f9fafb;
        border: 1px solid #e5e7eb;
        text-align: center;
    }
    /* Buttons */
    div.stButton > button:first-child {
        background: #2563eb;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    div.stButton > button:first-child:hover {
        background: #1e40af;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(37, 99, 235, 0.3);
    }
    /* Dataframe */
    .stDataFrame { border-radius: 12px; overflow: hidden; }
    </style>
    """,
    unsafe_allow_html=True
)

# Load model
MODEL_PATH = "outputs/model.pkl"
if not os.path.exists(MODEL_PATH):
    st.error("❌ Model not found. Please run `python train_model.py` first.")
    st.stop()

model = load(MODEL_PATH)

# Sidebar
with st.sidebar:
    st.title("⚙️ Model & Data")
    st.write("This app uses **TF-IDF + Logistic Regression**.")
    import json
    metrics_path = "outputs/metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
        st.metric("Accuracy", f"{metrics.get('accuracy',0):.2%}")
        if metrics.get("best_params"):
            st.json(metrics["best_params"])
    st.markdown("---")
    st.info("Upload CSV with `text` column for batch predictions.")

# Main layout
left, right = st.columns([2.2, 1])

with left:
    st.markdown("<div class='card'><h1>📰 Fake News Detector</h1><p>Enter text or upload CSV to classify news.</p></div>", unsafe_allow_html=True)

    # Text input
    user_input = st.text_area("Paste a headline or article:", height=160)

    if st.button("🔍 Predict"):
        if user_input.strip():
            cleaned = clean_text(user_input)
            pred = model.predict([cleaned])[0]
            lbl = get_label_name(pred)

            # confidence
            proba_arr = model.predict_proba([cleaned])[0]
            idx = list(model.classes_).index(pred)
            confidence = proba_arr[idx]

            color = "#ef4444" if pred == 1 else "#10b981"
            st.markdown(f"""
                <div class="result-card" style="border-left:8px solid {color};">
                    <h3 style="color:{color};margin:0;">Prediction: {lbl}</h3>
                    <p style="margin:0;">Confidence: {confidence*100:.2f}%</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("⚠️ Please enter some text.")

    st.markdown("---")
    st.subheader("📂 Batch Predictions")
    uploaded_file = st.file_uploader("Upload CSV (`text` column required)", type=["csv"])

    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            if "text" not in df.columns:
                st.error("CSV must contain a `text` column.")
            else:
                df["clean"] = df["text"].astype(str).apply(clean_text)
                df["pred"] = model.predict(df["clean"])
                df["pred_label"] = df["pred"].apply(lambda x: "Fake" if int(x)==1 else "Real")
                probs = model.predict_proba(df["clean"])
                idx_fake = list(model.classes_).index(1)
                df["fake_prob"] = probs[:, idx_fake]
                df["confidence"] = df.apply(lambda r: r["fake_prob"] if r["pred"]==1 else 1-r["fake_prob"], axis=1)

                st.dataframe(df[["text","pred_label","confidence"]].head(15))

                csv = df.to_csv(index=False).encode("utf-8")
                st.download_button("⬇️ Download Predictions", csv, "predictions.csv", "text/csv")
        except Exception as e:
            st.error(f"Error: {e}")

with right:
    st.markdown("<div class='card'><h3>📊 Model Performance</h3></div>", unsafe_allow_html=True)
    if os.path.exists("outputs/confusion_matrix.png"):
        st.image("outputs/confusion_matrix.png", caption="Confusion Matrix")
    else:
        st.info("No confusion matrix found.")

    st.markdown("<div class='card'><h3>☁️ Word Clouds</h3></div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if os.path.exists("outputs/wordcloud_fake.png"):
            st.image("outputs/wordcloud_fake.png", caption="Fake")
    with c2:
        if os.path.exists("outputs/wordcloud_real.png"):
            st.image("outputs/wordcloud_real.png", caption="Real")
