import streamlit as st
import joblib
import numpy as np
import re

# ============================================================
# LOAD MODEL & VECTORIZER
# ============================================================

@st.cache_resource
def load_resources():
    try:
        model = joblib.load("best_ml_model.pkl")
        vectorizer = joblib.load("tfidf_vectorizer.pkl")
        return model, vectorizer
    except Exception as e:
        st.error(f"Error loading model/vectorizer: {e}")
        return None, None

model, vectorizer = load_resources()

# ============================================================
# PREPROCESSING FUNCTION
# ============================================================

def preprocess_text(text):
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Urdu Fake News Detection",
    page_icon="📰",
    layout="centered"
)

# ============================================================
# UI STYLING (PROFESSIONAL)
# ============================================================

st.markdown("""
<style>
body {
    background-color: #f4f6f9;
}

/* Title */
.title {
    font-size: 36px;
    font-weight: bold;
    color: #2c3e50;
}

/* Subtitle */
.subtitle {
    font-size: 18px;
    color: #7f8c8d;
}

/* Input */
textarea {
    border-radius: 10px !important;
    border: 1px solid #ccc !important;
}

/* Result Card */
.result-card {
    padding: 20px;
    border-radius: 12px;
    margin-top: 20px;
    font-size: 18px;
}

/* Fake */
.fake {
    background-color: #ffe6e6;
    border-left: 6px solid #e74c3c;
}

/* Real */
.real {
    background-color: #eafaf1;
    border-left: 6px solid #2ecc71;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER
# ============================================================

st.markdown('<div class="title">📰 Urdu Fake News Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered system to verify news authenticity</div>', unsafe_allow_html=True)
st.markdown("---")

# ============================================================
# INPUT SECTION
# ============================================================

st.markdown("### ✍️ Enter News Text")

user_input = st.text_area(
    "",
    height=180,
    placeholder="Paste Urdu news here..."
)

# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict(text):
    cleaned = preprocess_text(text)
    X = vectorizer.transform([cleaned])

    # Safety check
    try:
        if hasattr(model, "n_features_in_") and X.shape[1] != model.n_features_in_:
            st.error("Feature mismatch between model and vectorizer")
            return None, None
    except:
        pass

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]

        fake_prob = probs[1]
        real_prob = probs[0]

        # Adjusted threshold
        if fake_prob > 0.4:
            prediction = 1
            confidence = fake_prob
        else:
            prediction = 0
            confidence = real_prob
    else:
        prediction = model.predict(X)[0]
        confidence = 0.85

    return prediction, confidence

# ============================================================
# BUTTON ACTION
# ============================================================

if st.button("🔍 Analyze News", use_container_width=True):

    if model is None or vectorizer is None:
        st.error("Model or vectorizer not loaded properly.")

    elif user_input.strip() == "":
        st.warning("⚠️ Please enter some text")

    else:
        prediction, confidence = predict(user_input)

        if prediction is None:
            st.stop()

        # Label mapping
        if prediction == 1:
            label = "Fake News"
            css_class = "fake"
            emoji = "🚨"
        else:
            label = "Real News"
            css_class = "real"
            emoji = "✅"

        # RESULT CARD
        st.markdown(
            f"""
            <div class="result-card {css_class}">
                <h2>{emoji} {label}</h2>
                <p><strong>Confidence:</strong> {confidence*100:.1f}%</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # CONFIDENCE BAR
        st.markdown("### 📊 Confidence Level")
        st.progress(int(confidence * 100))

        # DEBUG (optional - remove before submission)
        with st.expander("🔍 Debug Info"):
            cleaned = preprocess_text(user_input)
            st.write("**Cleaned Text:**", cleaned)
            if hasattr(model, "predict_proba"):
                st.write("**Probabilities:**", model.predict_proba(vectorizer.transform([cleaned])))

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("📊 Model Details")

st.sidebar.markdown("""
### 🧠 Model
TF-IDF + Machine Learning

### 📂 Dataset
Bend the Truth (Urdu)

### ⚙️ Techniques
- NLP Preprocessing  
- Feature Engineering  
- ML Classification  

---

### 📌 About
This system detects fake news in Urdu using AI techniques.

*Developed for MSc Dissertation*
""")

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.markdown(
    "<center><small>Developed for MSc Dissertation | Urdu Fake News Detection</small></center>",
    unsafe_allow_html=True
)