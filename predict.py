"""
predict.py - Email Classification prediction system.
CLI menu: 1) Single email  2) Bulk (CSV) classification
"""
import sys
import joblib
import pandas as pd
from preprocessing_common import preprocess

try:
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
except FileNotFoundError:
    print("Model not found. Run `python train_model.py` first.")
    sys.exit(1)


def predict_one(text):
    vec = vectorizer.transform([preprocess(text)])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    conf = dict(zip(model.classes_, proba))
    return pred, conf


def print_prediction(text):
    pred, conf = predict_one(text)
    print(f"\nEmail: {text}")
    print(f"Category: {pred}")
    print("Confidence scores:")
    for cls, p in sorted(conf.items(), key=lambda x: -x[1]):
        print(f"  {cls}: {p:.2%}")


def batch_predict(csv_path, text_col="email_text"):
    df = pd.read_csv(csv_path)
    preds = []
    for text in df[text_col]:
        pred, _ = predict_one(text)
        preds.append(pred)
    df["predicted_category"] = preds
    df.to_csv("batch_predictions.csv", index=False)
    print(f"\nSaved {len(df)} predictions to batch_predictions.csv")
    print(df.head())


def menu():
    print("=" * 50)
    print(" EMAIL CLASSIFICATION SYSTEM")
    print(" Categories: Spam, Promotion, Social, Important")
    print("=" * 50)
    print("1: Single email")
    print("2: Bulk classification (CSV file)")
    print("3: Exit")
    choice = input("Choose an option (1/2/3): ").strip()

    if choice == "1":
        email = input("Enter email text: ")
        print_prediction(email)
    elif choice == "2":
        path = input("Enter path to CSV file (must have an 'email_text' column): ").strip()
        batch_predict(path)
    elif choice == "3":
        sys.exit(0)
    else:
        print("Invalid choice.")


if __name__ == "__main__":
    while True:
        menu()
        again = input("\nRun again? (y/n): ").strip().lower()
        if again != "y":
            break
