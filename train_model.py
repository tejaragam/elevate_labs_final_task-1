"""
Train the Fake News Detector model, evaluate it, generate visualizations, and save the pipeline.

Produces:
- outputs/model.pkl        : saved trained pipeline (tfidf + classifier)
- outputs/confusion_matrix.png
- outputs/wordcloud_fake.png
- outputs/wordcloud_real.png
- outputs/metrics.json     : accuracy/precision/recall/f1
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from wordcloud import WordCloud
from joblib import dump

# ---------------------------
# Helpers
# ---------------------------

def load_dataset(path: str) -> pd.DataFrame:
    """Load dataset safely (handles commas & quotes)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Dataset file not found: {path}")
    
    try:
        df = pd.read_csv(path, quotechar='"', on_bad_lines="skip")
    except Exception as e:
        raise RuntimeError(f"❌ Failed to read dataset: {e}")
    return df


def clean_text(text: str) -> str:
    """Basic text cleaning (lowercase + strip)."""
    if not isinstance(text, str):
        return ""
    return text.lower().strip()


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize dataset:
    - Combine title + text into 'content'
    - Clean 'content'
    - Ensure label is integer 0/1
    """
    if "content" not in df.columns:
        title = df["title"] if "title" in df.columns else pd.Series([""] * len(df))
        text = df["text"] if "text" in df.columns else pd.Series([""] * len(df))
        df["content"] = (title.fillna("") + " " + text.fillna("")).str.strip()

    # Clean text
    df["content_clean"] = df["content"].apply(clean_text)

    # Ensure label is integer
    if df["label"].dtype == "object":
        label_map = {"real": 0, "fake": 1, "0": 0, "1": 1}
        df["label"] = df["label"].astype(str).str.lower().map(label_map)
    else:
        df["label"] = df["label"].astype(int)

    # Drop invalid rows
    df = df.dropna(subset=["label"])
    df = df[df["content_clean"].str.strip() != ""].reset_index(drop=True)

    return df


def build_and_train(df: pd.DataFrame):
    """Train model, evaluate, and save artifacts."""
    X = df["content_clean"].values
    y = df["label"].values

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Pipeline
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.9)),
        ("clf", LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=200)),
    ])

    # Grid Search
    param_grid = {
        "tfidf__max_features": [5000, 10000],
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "clf__C": [0.5, 1.0, 2.0],
    }

    grid = GridSearchCV(pipeline, param_grid, cv=3, n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)

    best = grid.best_estimator_
    print("✅ Best params:", grid.best_params_)

    # Evaluate
    y_pred = best.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    print("✅ Test accuracy:", acc)
    print(classification_report(y_test, y_pred))

    # Ensure outputs folder
    os.makedirs("outputs", exist_ok=True)

    # Save model
    dump(best, "outputs/model.pkl")

    # Save metrics
    metrics = {
        "accuracy": acc,
        "report": report,
        "best_params": grid.best_params_,
    }
    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    # WordClouds
    try:
        fake_text = " ".join(df[df["label"] == 1]["content"].astype(str).values)
        real_text = " ".join(df[df["label"] == 0]["content"].astype(str).values)

        if fake_text.strip():
            wc_fake = WordCloud(width=900, height=450, background_color="white").generate(fake_text)
            wc_fake.to_file("outputs/wordcloud_fake.png")
        if real_text.strip():
            wc_real = WordCloud(width=900, height=450, background_color="white").generate(real_text)
            wc_real.to_file("outputs/wordcloud_real.png")
    except Exception as e:
        print("⚠️ Wordcloud error:", e)

    print("🎉 Training complete. Artifacts saved to 'outputs/'.")


# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    print("📂 Loading dataset...")
    df = load_dataset("dataset.csv")
    df = prepare_data(df)

    print(f"✅ Dataset loaded: {len(df)} rows, class balance:\n{df['label'].value_counts()}")
    build_and_train(df)
