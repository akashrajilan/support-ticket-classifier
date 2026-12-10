from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import pipeline

DATA_DIR = Path("data/processed")
BASELINE_PATH = Path("artifacts/baseline/tfidf_logreg.joblib")
DISTILBERT_DIR = Path("artifacts/distilbert-ticket-classifier")
OUT_IMG = Path("artifacts/confusion_matrix_distilbert.png")


def main() -> None:
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    texts = test_df["text"].astype(str).tolist()
    y_true = test_df["category"].tolist()
    labels = sorted(test_df["category"].unique())

    # 1. Baseline evaluation on held-out test set
    baseline = joblib.load(BASELINE_PATH)
    base_preds = baseline.predict(texts).tolist()
    base_macro_f1 = f1_score(y_true, base_preds, average="macro")

    # 2. DistilBERT evaluation on held-out test set
    device = 0 if torch.cuda.is_available() else -1
    clf = pipeline(
        "text-classification",
        model=str(DISTILBERT_DIR),
        tokenizer=str(DISTILBERT_DIR),
        device=device,
        batch_size=32,
        truncation=True,
        max_length=128,
    )
    raw_preds = clf(texts)
    bert_preds = [item["label"] for item in raw_preds]
    bert_scores = [float(item["score"]) for item in raw_preds]
    bert_macro_f1 = f1_score(y_true, bert_preds, average="macro")

    print("=== Held-Out Test Set Summary ===")
    print(f"TF-IDF + Logistic Regression Macro F1: {base_macro_f1:.4f}")
    print(f"DistilBERT Macro F1:                   {bert_macro_f1:.4f}\n")

    print("=== DistilBERT Classification Report (Test Set) ===")
    print(classification_report(y_true, bert_preds, labels=labels, digits=4))

    # 3. Confusion matrix plot
    cm = confusion_matrix(y_true, bert_preds, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("DistilBERT Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig(OUT_IMG, dpi=150)
    print(f"Saved confusion matrix to {OUT_IMG}\n")

    # 4. Inspect up to 3 misclassified tickets
    errors = [
        (t, actual, pred, score)
        for t, actual, pred, score in zip(texts, y_true, bert_preds, bert_scores)
        if actual != pred
    ]
    print(f"Total DistilBERT test errors: {len(errors)} / {len(test_df)}")
    for idx, (t, actual, pred, score) in enumerate(errors[:3], start=1):
        print(f"\nError {idx}:")
        print(f"  Text:      {t}")
        print(f"  Actual:    {actual}")
        print(f"  Predicted: {pred} (score={score:.4f})")


if __name__ == "__main__":
    main()
