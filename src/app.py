import streamlit as st
import numpy as np
import joblib
from sentence_transformers import SentenceTransformer

# =========================
# Page Configuration
# =========================
st.set_page_config(
    page_title="NLP Model Tester",
    page_icon="🧠",
    layout="centered"
)

# =========================
# Header
# =========================
st.markdown(
    "<h1 style='text-align: center;'>🧪 NLP Model Tester</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align: center;'>Test your trained model with real text input</p>",
    unsafe_allow_html=True
)

st.divider()


@st.cache_resource
def load_resources():
    model = joblib.load(r"/home/younes/SC_project/src/models/xgboost.joblib")
    embedder = SentenceTransformer(r"/home/younes/SC_project/src/models/model")
    return model, embedder

model, embedder = load_resources()

# =========================
# UI Layout
# =========================
col1, col2 = st.columns([3, 1])

with col1:
    text_input = st.text_area(
        "✍️ Enter text",
        height=180,
        placeholder="Type your sentence here..."
    )

with col2:
    st.markdown("### ℹ️ Info")
    st.info(
        """
        - Same embedder used in training  
        - Same preprocessing  
        - Cached for speed
        """
    )

st.divider()

# =========================
# Prediction Logic
# =========================
if st.button("🚀 Predict", use_container_width=True):

    if text_input.strip() == "":
        st.warning("⚠️ Please enter some text.")
    else:
        with st.spinner("Generating embedding & predicting..."):

            embedding = embedder.encode([text_input])

            X = np.array(embedding).reshape(1, -1)

            # Predict class
            prediction = model.predict(X)[0]

            st.success(f"✅ Predicted class: **{prediction}**")

            # Predict probabilities if available
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X)[0]

                st.markdown("### 📊 Prediction Confidence")
                for i, p in enumerate(proba):
                    st.progress(float(p), text=f"Class {i}: {p:.2%}")
st.divider()
st.caption("Built with Streamlit • NLP Model Testing UI")
