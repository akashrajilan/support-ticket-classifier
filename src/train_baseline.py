from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline

DATA_DIR = Path("data/processed")
ARTIFACTS_DIR = Path("artifacts/baseline")


def main() -> None:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")

    X_train, y_train = train_df["text"], train_df["category"]
    X_val, y_val = val_df["text"], val_df["category"]

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                max_features=15000,
                sublinear_tf=True,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    pipeline.fit(X_train, y_train)
    val_preds = pipeline.predict(X_val)

    macro_f1 = f1_score(y_val, val_preds, average="macro")
    print(f"Validation Macro F1: {macro_f1:.4f}\n")
    print("Per-Category Metrics (Validation):")
    print(classification_report(y_val, val_preds, digits=4))

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ARTIFACTS_DIR / "tfidf_logreg.joblib")
    print(f"Saved baseline pipeline to {ARTIFACTS_DIR / 'tfidf_logreg.joblib'}")


if __name__ == "__main__":
    main()