"""Lightweight text cleaning — no heavy NLTK download required."""
import re
import string

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_NUM_RE = re.compile(r"\b\d+\b")
_MULTI_SPACE_RE = re.compile(r"\s+")

# A small built-in stopword list so we don't depend on an NLTK corpus download.
_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "so", "of", "to", "in", "on",
    "for", "with", "is", "are", "was", "were", "be", "been", "being", "it",
    "this", "that", "at", "by", "as", "from", "i", "you", "he", "she", "we",
    "they", "them", "his", "her", "its", "our", "your", "my", "me", "im",
}


def clean_text(text: str) -> str:
    """Normalize raw message text before vectorization."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = _URL_RE.sub(" httpaddr ", text)
    text = re.sub(r"[£$€]", " moneysymb ", text)
    text = _NUM_RE.sub(" numbr ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = _MULTI_SPACE_RE.sub(" ", text).strip()

    tokens = [t for t in text.split() if t not in _STOPWORDS]
    return " ".join(tokens)
