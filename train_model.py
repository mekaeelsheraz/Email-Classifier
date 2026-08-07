"""
train_model.py - Email Classification System
Classifies emails into: Spam, Promotion, Social, Important.
"""
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing_common import preprocess

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, classification_report, confusion_matrix)


def main():
    df = pd.read_csv("dataset.csv")
    df["clean_text"] = df["email_text"].apply(preprocess)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["category"], test_size=0.2, random_state=42, stratify=df["category"]
    )

    vectorizer = TfidfVectorizer(max_features=3000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)

    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred, average='macro'):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred, average='macro'):.4f}")
    print(f"F1-score:  {f1_score(y_test, y_pred, average='macro'):.4f}\n")
    print(classification_report(y_test, y_pred))

    labels = sorted(df["category"].unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Email Classification - Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")

    # Bonus: top keywords per category
    feature_names = np.array(vectorizer.get_feature_names_out())
    print("\nTop keywords per category:")
    for i, cls in enumerate(model.classes_):
        top_idx = np.argsort(model.coef_[i])[-10:][::-1]
        print(f"  {cls}: {', '.join(feature_names[top_idx])}")

    joblib.dump(model, "model.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")
    print("\nSaved model.pkl, vectorizer.pkl, confusion_matrix.png")


if __name__ == "__main__":
    main()
