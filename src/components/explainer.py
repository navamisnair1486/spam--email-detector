"""Model-agnostic-ish explainability: surfaces which words pushed a message
toward spam or ham.

For linear models (Logistic Regression, calibrated LinearSVC) we read the
learned coefficients directly, weighted by each word's TF-IDF value in the
message being explained -- fast, no extra dependency, and faithful to what
the model actually used for that message.

For non-linear models (Random Forest, Naive Bayes) we fall back to a tiny
occlusion-based method: remove one word at a time and see how much the
predicted spam-probability drops. Slower, but works for any model.
"""
import numpy as np

from src.utils.text_cleaning import clean_text


def _get_linear_coefficients(model):
    """Return a 1D array of per-feature coefficients if the model is linear,
    otherwise None."""
    inner = getattr(model, "estimator", model)  # unwrap CalibratedClassifierCV
    if hasattr(inner, "coef_"):
        return np.asarray(inner.coef_).ravel()
    # CalibratedClassifierCV wraps one estimator per CV fold; average them.
    if hasattr(model, "calibrated_classifiers_"):
        coefs = [c.estimator.coef_.ravel() for c in model.calibrated_classifiers_ if hasattr(c.estimator, "coef_")]
        if coefs:
            return np.mean(coefs, axis=0)
    return None


def explain_linear(model, vectorizer, text: str, top_k: int = 8):
    coefs = _get_linear_coefficients(model)
    if coefs is None:
        return None

    vec = vectorizer.transform([text])
    feature_names = np.array(vectorizer.get_feature_names_out())
    nonzero_idx = vec.nonzero()[1]

    contributions = []
    for idx in nonzero_idx:
        weight = vec[0, idx] * coefs[idx]
        contributions.append((feature_names[idx], float(weight)))

    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return contributions[:top_k]


def explain_occlusion(model, vectorizer, text: str, top_k: int = 8):
    """Model-agnostic fallback: word-removal importance."""
    words = clean_text(text).split()
    if not words:
        return []

    base_vec = vectorizer.transform([text])
    base_prob = model.predict_proba(base_vec)[0][1]

    contributions = []
    for i, w in enumerate(words):
        modified = " ".join(words[:i] + words[i + 1:])
        vec = vectorizer.transform([modified])
        prob = model.predict_proba(vec)[0][1]
        contributions.append((w, float(base_prob - prob)))  # positive = word pushed toward spam

    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return contributions[:top_k]


def explain_prediction(model, vectorizer, text: str, top_k: int = 8):
    """Best-effort explanation, using the fast linear method when possible."""
    result = explain_linear(model, vectorizer, text, top_k)
    if result is not None:
        return result, "linear-coefficients"
    return explain_occlusion(model, vectorizer, text, top_k), "occlusion"
