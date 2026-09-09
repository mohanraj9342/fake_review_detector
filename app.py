import os
import re
import string
import pickle

import nltk
import streamlit as st

nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in STOP_WORDS]
    return " ".join(tokens)


@st.cache_resource(show_spinner=False)
def load_artifacts():
    model_path = "models/best_model.pkl" if os.path.exists("models/best_model.pkl") else "best_model.pkl"
    vectorizer_path = "models/tfidf_vectorizer.pkl" if os.path.exists("models/tfidf_vectorizer.pkl") else "tfidf_vectorizer.pkl"
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


st.set_page_config(
    page_title="Fake Review Detector",
    page_icon="🛡️",
    layout="centered",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif; }
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    background: rgba(255,255,255,0.04) !important;
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 24px !important;
    padding: 2.5rem 3rem !important;
    margin-top: 2rem !important;
    box-shadow: 0 8px 60px rgba(0,0,0,0.5);
}
.hero-badge {
    display: inline-block;
    background: linear-gradient(90deg, #7c3aed, #4f46e5);
    color: #fff;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    padding: 4px 14px;
    border-radius: 999px;
    margin-bottom: 0.8rem;
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.5rem 0;
    line-height: 1.2;
}
.hero-sub { color: rgba(255,255,255,0.5); font-size: 0.95rem; margin-bottom: 0.5rem; }
.stat-row { display: flex; gap: 10px; justify-content: center; margin: 1.2rem 0 1.8rem 0; flex-wrap: wrap; }
.stat-pill {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 999px;
    padding: 5px 16px;
    color: rgba(255,255,255,0.75);
    font-size: 0.82rem;
    font-weight: 500;
}
.stat-pill span { color: #a78bfa; font-weight: 700; }
.fancy-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(167,139,250,0.5), transparent);
    margin: 1.5rem 0;
    border: none;
}
.stTextArea textarea {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(167,139,250,0.35) !important;
    border-radius: 14px !important;
    color: #e2e8f0 !important;
    font-size: 0.95rem !important;
    padding: 14px 16px !important;
}
.stTextArea textarea:focus {
    border: 1px solid rgba(167,139,250,0.8) !important;
    box-shadow: 0 0 0 3px rgba(124,58,237,0.18) !important;
}
.stTextArea label { color: rgba(255,255,255,0.8) !important; font-weight: 600 !important; }
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #7c3aed, #4f46e5) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 0.75rem 1.5rem !important;
    box-shadow: 0 4px 20px rgba(124,58,237,0.4) !important;
    transition: all 0.2s !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(124,58,237,0.6) !important;
}
.stButton > button[kind="secondary"] {
    background: rgba(255,255,255,0.07) !important;
    color: rgba(255,255,255,0.7) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
}
.result-card {
    border-radius: 18px;
    padding: 1.8rem 2rem;
    margin-top: 1.5rem;
    animation: slideUp 0.4s ease;
    position: relative;
    overflow: hidden;
}
.result-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 4px;
    border-radius: 18px 18px 0 0;
}
.result-fake {
    background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(220,38,38,0.08));
    border: 1px solid rgba(239,68,68,0.35);
}
.result-fake::before { background: linear-gradient(90deg, #ef4444, #dc2626); }
.result-genuine {
    background: linear-gradient(135deg, rgba(16,185,129,0.15), rgba(5,150,105,0.08));
    border: 1px solid rgba(16,185,129,0.35);
}
.result-genuine::before { background: linear-gradient(90deg, #10b981, #059669); }
.result-icon { font-size: 2.8rem; margin-bottom: 0.4rem; }
.result-verdict { font-size: 1.9rem; font-weight: 800; color: #fff; margin-bottom: 0.3rem; }
.result-desc { font-size: 0.92rem; color: rgba(255,255,255,0.55); margin-bottom: 1.2rem; }
.confidence-badge {
    display: inline-block;
    border-radius: 999px;
    padding: 4px 16px;
    font-size: 0.88rem;
    font-weight: 700;
}
.conf-fake { background: rgba(239,68,68,0.25); color: #fca5a5; }
.conf-genuine { background: rgba(16,185,129,0.25); color: #6ee7b7; }
.meter-section {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 1.4rem 1.8rem;
    margin-top: 1.2rem;
}
.meter-title {
    color: rgba(255,255,255,0.7);
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 1rem;
}
.prob-bar-wrap {
    background: rgba(255,255,255,0.07);
    border-radius: 999px;
    height: 14px;
    overflow: hidden;
    margin-bottom: 0.6rem;
    display: flex;
}
.prob-bar-genuine {
    height: 100%;
    background: linear-gradient(90deg, #10b981, #34d399);
    border-radius: 999px 0 0 999px;
}
.prob-bar-fake {
    height: 100%;
    background: linear-gradient(90deg, #f87171, #ef4444);
    border-radius: 0 999px 999px 0;
}
.prob-labels { display: flex; justify-content: space-between; font-size: 0.82rem; color: rgba(255,255,255,0.5); margin-top: 0.4rem; }
.prob-val-genuine { color: #34d399; font-weight: 700; }
.prob-val-fake { color: #f87171; font-weight: 700; }
.metric-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 1rem; }
.metric-box {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-box .val { font-size: 1.7rem; font-weight: 800; color: #fff; line-height: 1; }
.metric-box .lbl { font-size: 0.78rem; color: rgba(255,255,255,0.45); margin-top: 4px; font-weight: 500; text-transform: uppercase; letter-spacing: 0.8px; }
.footer {
    text-align: center;
    color: rgba(255,255,255,0.25);
    font-size: 0.78rem;
    margin-top: 2rem;
    padding-top: 1.2rem;
    border-top: 1px solid rgba(255,255,255,0.06);
}
@keyframes slideUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center; padding:0.5rem 0;">
    <h1 class="hero-title">Fake Review Detector</h1>
    <p class="hero-sub">NLP-based system trained on 50,000 Amazon product reviews.</p>
</div>
<div class="fancy-divider"></div>
""", unsafe_allow_html=True)

st.markdown("""
<p style="text-align:center; color:rgba(255,255,255,0.45); font-size:0.95rem; margin: 0 0 1.5rem 0; line-height:1.7;">
This tool analyzes product review text and predicts whether it is likely
<strong style="color:rgba(255,255,255,0.7);">genuine</strong> or
<strong style="color:rgba(255,255,255,0.7);">deceptive</strong> using Machine Learning.
</p>
""", unsafe_allow_html=True)

try:
    model, vectorizer = load_artifacts()
except FileNotFoundError:
    st.error("**Model files not found.** Run the Jupyter Notebook first to generate `best_model.pkl` and `tfidf_vectorizer.pkl`.")
    st.stop()

st.markdown("**✍️ &nbsp;Paste a product review to analyse:**")
review_input = st.text_area(
    label="review",
    placeholder='e.g. "This product is absolutely amazing! Best purchase ever. Highly recommend to everyone!!!"',
    height=160,
    label_visibility="collapsed",
)

col_btn1, col_btn2 = st.columns([5, 1])
with col_btn1:
    predict_btn = st.button("🔍  Analyse Review", use_container_width=True, type="primary")
with col_btn2:
    clear_btn = st.button("✕  Clear", use_container_width=True, type="secondary")

if predict_btn:
    if not review_input.strip():
        st.warning("⚠️  Please enter a review before clicking Analyse.")
    else:
        with st.spinner("Analysing …"):
            cleaned      = clean_text(review_input)
            vec          = vectorizer.transform([cleaned])
            label        = int(model.predict(vec)[0])
            proba        = model.predict_proba(vec)[0]
            genuine_prob = float(proba[0]) * 100
            fake_prob    = float(proba[1]) * 100
            confidence   = float(proba[label]) * 100

        if label == 1:
            st.markdown(f"""
            <div class="result-card result-fake">
                <div class="result-icon">❌</div>
                <div class="result-verdict">FAKE REVIEW</div>
                <div class="result-desc">This review may be deceptive or spam-like.</div>
                <span class="confidence-badge conf-fake">Confidence: {confidence:.1f}%</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card result-genuine">
                <div class="result-icon">✅</div>
                <div class="result-verdict">GENUINE REVIEW</div>
                <div class="result-desc">This review appears to be authentic.</div>
                <span class="confidence-badge conf-genuine">Confidence: {confidence:.1f}%</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="meter-section">
            <div class="meter-title">📊 &nbsp;Probability Breakdown</div>
            <div class="prob-bar-wrap">
                <div class="prob-bar-genuine" style="width:{genuine_prob:.1f}%"></div>
                <div class="prob-bar-fake" style="width:{fake_prob:.1f}%"></div>
            </div>
            <div class="prob-labels">
                <span>✅ Genuine &nbsp;<span class="prob-val-genuine">{genuine_prob:.1f}%</span></span>
                <span>🚨 Fake &nbsp;<span class="prob-val-fake">{fake_prob:.1f}%</span></span>
            </div>
            <div class="metric-grid">
                <div class="metric-box">
                    <div class="val" style="color:#34d399;">{genuine_prob:.1f}%</div>
                    <div class="lbl">Genuine Score</div>
                </div>
                <div class="metric-box">
                    <div class="val" style="color:#f87171;">{fake_prob:.1f}%</div>
                    <div class="lbl">Fake Score</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


st.markdown("""
<div style="text-align:center; margin-top:2.5rem; padding-top:1.2rem; border-top:1px solid rgba(255,255,255,0.06);">
    <p style="color:rgba(255,255,255,0.35); font-size:0.82rem; margin:0 0 0.6rem 0;">
        Built using TF-IDF + Logistic Regression
    </p>
    <p style="color:rgba(255,255,255,0.55); font-size:0.88rem; margin:0 0 0.5rem 0; font-weight:500;">
        Developed by &nbsp;<span style="color:#e2e8f0; font-weight:700;">Mohanraj V</span>
    </p>
    <div style="display:flex; justify-content:center; gap:10px; flex-wrap:wrap; margin-top:0.6rem;">
        <a href="https://github.com/mohanraj9342/" target="_blank"
           style="display:inline-flex; align-items:center; gap:7px;
                  background:rgba(255,255,255,0.07); border:1px solid rgba(255,255,255,0.15);
                  border-radius:999px; padding:6px 18px; text-decoration:none;
                  color:rgba(255,255,255,0.85); font-size:0.83rem; font-weight:600;
                  transition:all 0.2s;">
            <svg height="16" width="16" viewBox="0 0 16 16" fill="rgba(255,255,255,0.8)">
              <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38
                       0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13
                       -.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66
                       .07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15
                       -.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27
                       .68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12
                       .51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48
                       0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/>
            </svg>
            GitHub
        </a>
        <a href="mailto:mohanrajvelayutham08@gmail.com"
           style="display:inline-flex; align-items:center; gap:7px;
                  background:rgba(255,255,255,0.07); border:1px solid rgba(255,255,255,0.15);
                  border-radius:999px; padding:6px 18px; text-decoration:none;
                  color:rgba(255,255,255,0.85); font-size:0.83rem; font-weight:600;
                  transition:all 0.2s;">
            <svg height="16" width="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <rect width="20" height="16" x="2" y="4" rx="2"/><path d="m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7"/>
            </svg>
            mohanrajvelayutham08@gmail.com
        </a>
    </div>
</div>
""", unsafe_allow_html=True)

