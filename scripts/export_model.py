#!/usr/bin/env python3
"""
Model Exporter & Validation Script
===================================
Exports the scikit-learn Logistic Regression model and TF-IDF vectorizer
to a lightweight, compact JSON file for 100% client-side execution in JavaScript.
Validates numerical parity against scikit-learn.
"""

import os
import sys
import json
import math
import string
import re
import pickle
import numpy as np

def find_file(filename, search_paths):
    for p in search_paths:
        target = os.path.join(p, filename)
        if os.path.exists(target):
            return target
    raise FileNotFoundError(f"Could not find {filename} in {search_paths}")

def main():
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    search_dirs = [os.path.join(root_dir, "models"), root_dir]

    model_path = find_file("best_model.pkl", search_dirs)
    vec_path = find_file("tfidf_vectorizer.pkl", search_dirs)

    print(f"Loading model from: {model_path}")
    print(f"Loading vectorizer from: {vec_path}")

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(vec_path, "rb") as f:
        vec = pickle.load(f)

    # Standard NLTK English stopwords
    stopwords = [
        "a", "about", "above", "after", "again", "against", "ain", "all", "am", "an", "and", "any", "are", "aren",
        "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
        "can", "couldn", "couldn't", "d", "did", "didn", "didn't", "do", "does", "doesn", "doesn't", "doing",
        "don", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn", "hadn't",
        "has", "hasn", "hasn't", "have", "haven", "haven't", "having", "he", "her", "here", "hers", "herself",
        "him", "himself", "his", "how", "i", "if", "in", "into", "is", "isn", "isn't", "it", "it's", "its",
        "itself", "just", "ll", "m", "ma", "me", "mightn", "mightn't", "more", "most", "mustn", "mustn't",
        "my", "myself", "needn", "needn't", "no", "nor", "not", "now", "o", "of", "off", "on", "once", "only",
        "or", "other", "our", "ours", "ourselves", "out", "over", "own", "re", "s", "same", "shan", "shan't",
        "she", "she's", "should", "should've", "shouldn", "shouldn't", "so", "some", "such", "t", "than", "that",
        "that'll", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this",
        "those", "through", "to", "too", "under", "until", "up", "ve", "very", "was", "wasn", "wasn't", "we",
        "were", "weren", "weren't", "what", "when", "where", "which", "while", "who", "whom", "why", "will",
        "with", "won", "won't", "wouldn", "wouldn't", "y", "you", "you'd", "you'll", "you're", "you've", "your",
        "yours", "yourself", "yourselves"
    ]

    vocab = vec.vocabulary_
    idf = vec.idf_
    coef = model.coef_[0]
    intercept = float(model.intercept_[0])

    # Extract top fake and genuine features for explainability UI
    inv_vocab = {idx: term for term, idx in vocab.items()}
    sorted_indices = np.argsort(coef)
    top_genuine = [{"term": inv_vocab[i], "weight": round(float(coef[i]), 4), "idf": round(float(idf[i]), 4)} for i in sorted_indices[:25]]
    top_fake = [{"term": inv_vocab[i], "weight": round(float(coef[i]), 4), "idf": round(float(idf[i]), 4)} for i in sorted_indices[-25:][::-1]]

    # Compact term weights: term -> [round(idf, 4), round(weight, 4)]
    term_dict = {}
    for term, idx in vocab.items():
        term_dict[term] = [round(float(idf[idx]), 4), round(float(coef[idx]), 4)]

    export_payload = {
        "metadata": {
            "name": "Fake Review Detector - Logistic Regression + TF-IDF",
            "version": "1.0.0",
            "classes": ["Genuine", "Fake"],
            "dataset_size": 50000,
            "test_accuracy": 0.7272,
            "roc_auc": 0.7971,
            "num_features": len(vocab),
            "ngram_range": [1, 2],
            "sublinear_tf": True
        },
        "intercept": round(intercept, 6),
        "stopwords": stopwords,
        "top_features": {
            "fake": top_fake,
            "genuine": top_genuine
        },
        "terms": term_dict
    }

    # Verify parity on test reviews
    test_reviews = [
        "This is absolutely the BEST product I have ever purchased in my entire life!!! Amazing quality, super fast delivery, exceeded ALL my expectations!!! 5 stars is not enough! Buy this NOW you will NOT regret it!!!",
        "I have been using this blender for about three months now. It handles frozen fruit smoothies well and the motor is quiet compared to my old one. The lid seal could be tighter. Overall happy with the purchase for the price.",
        "Works fine. Does what it says. Arrived on time."
    ]

    stop_set = set(stopwords)
    def clean_text(text: str) -> str:
        text = text.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\d+", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        tokens = [t for t in text.split() if t not in stop_set]
        return " ".join(tokens)

    print("\n--- Numerical Parity Verification ---")
    all_passed = True
    for review in test_reviews:
        cleaned = clean_text(review)
        x_sk = vec.transform([cleaned])
        sk_prob_fake = float(model.predict_proba(x_sk)[0][1])

        # Manual math
        tokens = cleaned.split()
        terms = []
        for t in tokens:
            terms.append(t)
        for i in range(len(tokens) - 1):
            terms.append(f"{tokens[i]} {tokens[i+1]}")

        counts = {}
        for t in terms:
            counts[t] = counts.get(t, 0) + 1

        feature_vals = {}
        sum_sq = 0.0
        for t, c in counts.items():
            if t in term_dict:
                idf_val, w_val = term_dict[t]
                tf = 1.0 + math.log(c)
                val = tf * idf_val
                feature_vals[t] = (val, w_val)
                sum_sq += val * val

        norm = math.sqrt(sum_sq)
        dot = 0.0
        if norm > 0:
            for t, (val, w_val) in feature_vals.items():
                dot += (val / norm) * w_val

        z = dot + export_payload["intercept"]
        manual_prob_fake = 1.0 / (1.0 + math.exp(-z))

        diff = abs(sk_prob_fake - manual_prob_fake)
        print(f"Review: '{review[:40]}...'")
        print(f"  Sklearn Fake Prob: {sk_prob_fake*100:.4f}% | Exported Math: {manual_prob_fake*100:.4f}% | Diff: {diff:.2e}")
        if diff > 1e-4:
            all_passed = False

    if not all_passed:
        print("❌ Warning: Numerical parity check deviated beyond threshold!")
        sys.exit(1)
    else:
        print("✅ Numerical parity verified successfully!")

    # Save destinations
    destinations = [
        os.path.join(root_dir, "docs", "data", "model_weights.json"),
        os.path.join(root_dir, "models", "model_weights.json")
    ]

    for dest in destinations:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "w", encoding="utf-8") as f:
            json.dump(export_payload, f, separators=(",", ":"))
        size_kb = os.path.getsize(dest) / 1024
        print(f"Exported model weights to: {dest} ({size_kb:.1f} KB)")

    print("\nModel export completed successfully!")

if __name__ == "__main__":
    main()
