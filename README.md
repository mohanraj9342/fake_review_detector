#  Fake Product Review Detection

A machine learning system that detects fake product reviews in e-commerce using **NLP** and **Logistic Regression**, trained on 50,000 Amazon product reviews.

<!-- Once deployed, add the Streamlit badge here:
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](YOUR_STREAMLIT_URL)
-->

---

## 📌 Overview

Fake reviews undermine consumer trust and marketplace integrity. This project builds a supervised binary text classification pipeline to distinguish between:

| Label | Meaning |
|-------|---------|
| `1` | **Fake Review** — suspicious, incentivized, or bot-generated |
| `0` | **Genuine Review** — authentic, verified user experience |

---

## ⚙️ Tech Stack

- **Language**: Python 3.x
- **ML / NLP**: scikit-learn, NLTK
- **Vectorization**: TF-IDF (unigrams + bigrams, 10K features)
- **Model**: Logistic Regression (`C=2.0`, `solver=liblinear`)
- **Web App**: Streamlit
- **Data**: Amazon product reviews dataset (50,000 samples)

---

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Test Accuracy | **72.72%** |
| AUC Score | **0.7971** |
| CV Accuracy (5-Fold) | ~72% ± low std |
| Model Size | **~79 KB** |

> Random Forest achieved 78.39% accuracy but produced a **164 MB** model — impractical for deployment. Logistic Regression offers comparable performance at a fraction of the size.

---

## 🗂️ Project Structure

```
fake_review_detection/
├── app.py                      # Streamlit web application
├── fake_review_detection.ipynb # Full ML pipeline notebook
├── data.csv                    # Dataset (50,000 Amazon reviews)
├── best_model.pkl              # Trained Logistic Regression model
├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer
├── requirements.txt            # Python dependencies
└── .gitignore
```

---

## 🚀 Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/mohanraj9342/fake_review_detection.git
cd fake_review_detection

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit app
streamlit run app.py
```

---

## 🌐 Live Demo

> 🔗 **Streamlit deployment link will be added after deployment.**

---

