# 🛡️ VeriText Forensics — Fake Product Review Detector

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-06b6d4?style=for-the-badge&logo=githubpages&logoColor=white)](https://mohanraj9342.github.io/fake_review_detector/)
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Model Accuracy](https://img.shields.io/badge/Test%20Accuracy-72.72%25-10B981?style=for-the-badge)](https://mohanraj9342.github.io/fake_review_detector/)
[![ROC AUC](https://img.shields.io/badge/ROC--AUC-0.7971-8B5CF6?style=for-the-badge)](https://mohanraj9342.github.io/fake_review_detector/)

> **VeriText Forensics** is a machine learning textual forensic system that detects deceptive, incentivized, and bot-generated e-commerce reviews using **NLP**, **TF-IDF Feature Extraction**, and **Optimized Logistic Regression** trained on **50,000 Amazon product reviews**.

Featuring a **100% client-side in-browser inference engine**, the live application runs entirely inside your browser on **GitHub Pages** with sub-millisecond predictions, zero server costs, zero cold starts, and absolute data privacy.

---

## 🌐 Live Web Demo

### 🔗 **[Explore Live Demo on GitHub Pages](https://mohanraj9342.github.io/fake_review_detector/)**

- ⚡ **Zero Server Latency**: Executes inference directly via client-side Web APIs in $< 10$ milliseconds.
- 🔒 **100% On-Device Privacy**: Review text never leaves your browser; no server logs or external telemetry.
- 🔬 **X-Ray Token Heatmap**: Highlights specific n-grams that triggered the classification with feature weights.
- 📊 **Forensic Linguistic Signals**: Analyzes superlative/hyperbole density, concrete specificity, and urgency rhythm.
- 📋 **Amazon Case Studies**: One-click presets testing bot praise, verified consumer testing, and deceptive seller promotions.

---

## 📌 Problem & Classification Task

Fake and incentivized product reviews distort consumer trust and manipulate marketplace algorithms. This system performs supervised binary text classification:

| Class | Verdict | Linguistic Markers |
| :---: | :--- | :--- |
| `1` | **Deceptive / Fake Review** | Superlative hedging (*"seems"*, *"see"*, *"photo"*), extreme ungrounded praise (*"best ever"*, *"amazing"*), urgency cues. |
| `0` | **Authentic / Genuine Review** | Concrete temporal context (*"three months"*, *"bought"*), functional trade-offs, specific physical attributes (*"closure"*, *"leaked"*). |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Raw Review Text] --> B[Text Preprocessing]
    B -->|Lowercasing, Punctuation Removal, Regex Digits, Stopwords| C[Cleaned Token Stream]
    C --> D[N-Gram Feature Extraction: Unigrams + Bigrams]
    D --> E[Sublinear TF-IDF Vectorization: 10,000 Features]
    E --> F[L2 Normalization]
    F --> G[Logistic Regression Inference: z = w·x + b]
    G --> H[Sigmoid Probability Function: P_fake = 1 / 1 + e^-z]
    H --> I{Threshold: P_fake >= 0.5}
    I -->|Yes| J[🚨 DECEPTIVE REVIEW]
    I -->|No| K[✅ AUTHENTIC REVIEW]
    H --> L[Token-Level Feature Attribution & Forensic Matrix]
```

---

## 📊 Model Benchmarks & Comparison

| Metric | Logistic Regression (Production) | Random Forest (Explored) |
| :--- | :---: | :---: |
| **Test Accuracy** | **72.72%** | 78.39% |
| **ROC-AUC Score** | **0.7971** | 0.8120 |
| **5-Fold Cross Validation** | **~72.0%** ($\pm 0.005$) | ~77.8% |
| **Model Disk Size** | **~79 KB** (Serialized) | **164 MB** |
| **Deployment Suitability** | 🚀 **Instant Client-Side & Static Web** | ❌ Impractical for static browser deployment |

> **Architectural Decision**: Logistic Regression delivers comparable discriminative power at **0.05% of the memory footprint** of Random Forest, enabling pure on-device client-side inference over GitHub Pages.

---

## 🗂️ Clean Repository Organization

The repository is structured following industry standards for reproducible ML research and static web deployment:

```
fake_review_detector/
├── .github/
│   └── workflows/
│       └── deploy-pages.yml            # Automated GitHub Pages CI/CD workflow
├── docs/                               # 🌟 GitHub Pages Live Demo Application
│   ├── index.html                      # Cyber-Obsidian UI layout & semantic HTML5
│   ├── css/
│   │   └── style.css                   # Custom responsive glassmorphism & radar styling
│   ├── js/
│   │   ├── detector.js                 # Pure client-side ML engine (TF-IDF + Logistic Regression)
│   │   └── app.js                      # UI controller, token heatmap, & diagnostics
│   ├── data/
│   │   └── model_weights.json          # Exported 10,000 vocabulary IDFs & feature weights (279 KB)
│   └── assets/
│       └── favicon.svg                 # Brand forensics icon
├── models/                             # 🧠 Trained ML Artifacts & Checkpoints
│   ├── best_model.pkl                  # Trained Logistic Regression scikit-learn model
│   ├── tfidf_vectorizer.pkl            # Fitted TF-IDF vectorizer (10,000 n-grams)
│   └── model_weights.json              # Exported JSON model weights
├── notebooks/                          # 📓 Jupyter Notebooks
│   └── fake_review_detection.ipynb     # Complete training pipeline, EDA, and evaluations
├── scripts/                            # 🛠️ Maintenance & Automation Scripts
│   └── export_model.py                 # Automated pickle-to-JSON exporter with parity validation
├── app.py                              # Streamlit web application (alternative local runner)
├── index.html                          # Root redirect for GitHub Pages branch compatibility
├── requirements.txt                    # Python dependencies
├── runtime.txt                         # Runtime configuration
└── README.md                           # Project documentation
```

---

## 🚀 Getting Started Locally

### Option 1: Run the GitHub Pages Web App (Recommended)

You can launch the static web demo using any local HTTP server:

```bash
# Clone the repository
git clone https://github.com/mohanraj9342/fake_review_detector.git
cd fake_review_detector

# Start a local HTTP server from the docs directory
python3 -m http.server 8080 --directory docs

# Open your browser at:
# http://localhost:8080
```

### Option 2: Run the Streamlit Application

If you want to run the original Python Streamlit interface:

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run Streamlit
streamlit run app.py
```

### Option 3: Re-export & Validate Model Weights

To re-extract the model parameters and verify exact numerical parity with scikit-learn:

```bash
python3 scripts/export_model.py
```

---

## 🌐 Deploying to GitHub Pages

To host your own copy on GitHub Pages:

1. Push your repository to GitHub.
2. In your repository, navigate to **Settings** $\rightarrow$ **Pages**.
3. Under **Build and deployment**:
   - **Source**: Select `Deploy from a branch`.
   - **Branch**: Select `main` and folder `/docs`.
   - Click **Save**.
4. Your live app will be published at `https://<your-username>.github.io/fake_review_detector/` within 1–2 minutes.

*(Alternatively, the included `.github/workflows/deploy-pages.yml` will automatically deploy your app upon push).*

---

## 👨‍💻 Author

**Mohanraj V**  
- GitHub: [@mohanraj9342](https://github.com/mohanraj9342)  
- Email: [mohanrajvelayutham08@gmail.com](mailto:mohanrajvelayutham08@gmail.com)  
- Project: [fake_review_detector](https://github.com/mohanraj9342/fake_review_detector)

---

## 📄 License

This project is open-source and available under the MIT License.
