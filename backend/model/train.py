import os
import re
import string
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve
)

DATA_PATH = "../data/spam.csv"
MODEL_PATH = "../saved/spam_model.pkl"
THRESHOLD_PATH = "../saved/threshold.pkl"


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def find_best_threshold(y_true, probs):
    precision, recall, thresholds = precision_recall_curve(y_true, probs)

    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_index = np.argmax(f1_scores)

    return thresholds[best_index]


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    df["Spam/Ham"] = df["Spam/Ham"].str.lower()
    df["Subject"] = df["Subject"].fillna("")
    df["Message"] = df["Message"].fillna("")

    df["text"] = (df["Subject"] + " " + df["Message"]).apply(clean_text)

    X = df["text"]
    y = df["Spam/Ham"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Building pipeline...")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("clf", LogisticRegression(
            max_iter=3000,
            class_weight="balanced"
        ))
    ])

    param_grid = {
        "tfidf__max_features": [10000, 20000],
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [2, 5],
        "clf__C": [0.1, 1, 5]
    }

    grid = GridSearchCV(
        pipeline,
        param_grid,
        cv=3,
        scoring="f1_weighted",
        n_jobs=-1,
        verbose=2
    )

    print("Training with hyperparameter tuning...")
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    print("\nBest Parameters:")
    print(grid.best_params_)

    print("\nEvaluating...")

    probs = best_model.predict_proba(X_test)[:, list(best_model.classes_).index("spam")]

    best_threshold = find_best_threshold(y_test == "spam", probs)

    preds = (probs >= best_threshold).astype(int)
    preds = np.where(preds == 1, "spam", "ham")

    print("\nROC-AUC:", roc_auc_score(y_test == "spam", probs))
    print("\nClassification Report:\n")
    print(classification_report(y_test, preds))
    print("\nConfusion Matrix:\n")
    print(confusion_matrix(y_test, preds))

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(best_threshold, THRESHOLD_PATH)

    print("\nModel saved successfully!")
    print("Optimal Threshold:", best_threshold)


if __name__ == "__main__":
    main()