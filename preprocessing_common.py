"""
preprocessing_common.py
------------------------
A small, dependency-light text preprocessing toolkit used across the
internship NLP tasks (3, 4, 5, 7, 8).

Why a custom lemmatizer instead of nltk's WordNetLemmatizer?
This machine has no internet access to download the NLTK 'wordnet'
corpus, so a compact rule-based lemmatizer (irregular-word dictionary +
suffix-stripping rules) is used instead. It is not linguistically
perfect, but it normalizes common English inflections well enough for
TF-IDF based classifiers, and it has zero external downloads.
"""

import re
import string
from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words("english"))

# A handful of common irregular forms -> base form
IRREGULAR = {
    "is": "be", "am": "be", "are": "be", "was": "be", "were": "be", "been": "be",
    "has": "have", "had": "have", "having": "have",
    "does": "do", "did": "do", "doing": "do",
    "better": "good", "best": "good",
    "worse": "bad", "worst": "bad",
    "went": "go", "gone": "go",
    "children": "child", "men": "man", "women": "woman", "people": "person",
    "mice": "mouse", "geese": "goose",
}


def simple_lemmatize(word: str) -> str:
    """Rule-based lemmatizer: irregular dictionary lookup, then suffix rules."""
    w = word.lower()
    if w in IRREGULAR:
        return IRREGULAR[w]

    # verb/noun suffix rules (ordered longest-first to avoid partial strips)
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) > 5:
        stem = w[:-3]
        if len(stem) >= 2 and stem[-1] == stem[-2]:  # running -> run
            stem = stem[:-1]
        return stem
    if w.endswith("ied") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ed") and len(w) > 4:
        stem = w[:-2]
        if len(stem) >= 2 and stem[-1] == stem[-2]:  # stopped -> stop
            stem = stem[:-1]
        return stem
    if w.endswith("es") and len(w) > 4:
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    if w.endswith("ly") and len(w) > 4:
        return w[:-2]
    return w


def clean_text(text: str) -> str:
    """Lowercase + strip punctuation/numbers/extra whitespace."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)          # urls
    text = re.sub(r"[^a-z\s]", " ", text)                    # keep letters only
    text = re.sub(r"\s+", " ", text).strip()
    return text


def custom_tokenize(text: str):
    """Custom regex-based tokenizer (no library tokenizer used)."""
    return re.findall(r"\b[a-z]+\b", text)


def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def lemmatize_tokens(tokens):
    return [simple_lemmatize(t) for t in tokens]


def preprocess(text: str) -> str:
    """Full pipeline: clean -> tokenize -> remove stopwords -> lemmatize -> join."""
    cleaned = clean_text(text)
    tokens = custom_tokenize(cleaned)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize_tokens(tokens)
    return " ".join(tokens)
