# Email Classification System

Classifies emails into **Spam, Promotion, Social, or Important**
(similar to Gmail-style filtering).

## Approach
- **Dataset:** 240 labeled emails, 60 per category, `dataset.csv`.
- **Preprocessing:** lowercasing, punctuation removal, stopword removal,
  custom tokenization, rule-based lemmatization (`preprocessing_common.py`).
- **Features:** `TfidfVectorizer` (top 3000 terms).
- **Model:** Logistic Regression (multi-class, one-vs-rest).
- **Evaluation:** 80/20 split — Accuracy, macro Precision/Recall/F1, and a
  4x4 confusion matrix (`confusion_matrix.png`).
- **Bonus:** top predictive keywords printed per category.

## Files
```
Email_Classifier/
│── dataset.csv
│── make_dataset.py
│── train_model.py
│── predict.py
│── preprocessing_common.py
│── model.pkl / vectorizer.pkl     (created by train_model.py)
│── confusion_matrix.png
│── README.md
```

## How to run
```bash
pip install pandas scikit-learn matplotlib seaborn joblib nltk
python train_model.py     # trains, prints metrics + top keywords, saves plot
python predict.py         # interactive CLI (single or bulk classification)
```

### Example
```
Enter email text: Congratulations! You have won a $500 gift card. Click here now!
Category: Spam
Confidence scores:
  Spam: 66.8%
  Social: 12.2%
  Important: 10.9%
  Promotion: 10.2%
```

## Bonus features implemented
- ✅ Prediction confidence score (per-class probabilities)
- ✅ Model persistence via `joblib`
- ✅ Bulk classification (CSV in → `batch_predictions.csv` out)
- ✅ Top keywords identified per category
- ✅ CLI menu (single / bulk)

## Notes
- Dataset is synthetically templated for demonstration purposes; the same
  pipeline works unchanged on a real email corpus (e.g. Enron spam dataset)
  — just swap the CSV, keeping `email_text` / `category` column names (or
  update the column names in the scripts).
