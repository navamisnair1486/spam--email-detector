"""Loads trained artifacts and serves predictions + explanations."""
import joblib

from src.config import config
from src.components.explainer import explain_prediction


class SpamPredictor:
    def __init__(self):
        self.model = joblib.load(config.MODEL_PATH)
        self.vectorizer = joblib.load(config.VECTORIZER_PATH)

    def predict(self, text: str) -> dict:
        vec = self.vectorizer.transform([text])
        pred = int(self.model.predict(vec)[0])
        proba = self.model.predict_proba(vec)[0]

        contributions, method = explain_prediction(self.model, self.vectorizer, text)

        return {
            "label": "spam" if pred == 1 else "ham",
            "confidence": round(float(proba[pred]), 4),
            "spam_probability": round(float(proba[1]), 4),
            "top_words": contributions,
            "explanation_method": method,
        }

    def predict_batch(self, texts: list) -> list:
        return [self.predict(t) for t in texts]
