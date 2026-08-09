"""Trains and cross-validates multiple candidate models, returns the best one."""
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.config import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_MODEL_FACTORY = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000),
    # LinearSVC has no predict_proba by default; calibrate it so the app can
    # show a confidence score, not just a hard label.
    "linear_svm": lambda: CalibratedClassifierCV(LinearSVC(), cv=3),
    "random_forest": lambda: RandomForestClassifier(n_estimators=200, random_state=config.RANDOM_STATE),
    "naive_bayes": lambda: MultinomialNB(),
}


def train_and_select_best(X_train_vec, y_train, X_test_vec, y_test):
    """Cross-validates every candidate model, evaluates on the held-out test
    set, and returns the best model along with a metrics report for all of
    them (useful for the README / model card)."""
    results = {}
    best_name, best_model, best_f1 = None, None, -1.0

    for name in config.MODEL_CANDIDATES:
        logger.info(f"Training candidate model: {name}")
        model = _MODEL_FACTORY[name]()

        cv_scores = cross_val_score(model, X_train_vec, y_train, cv=config.CV_FOLDS, scoring="f1")
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_test_vec)

        metrics = {
            "cv_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_f1_std": round(float(cv_scores.std()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "test_precision": round(float(precision_score(y_test, preds)), 4),
            "test_recall": round(float(recall_score(y_test, preds)), 4),
            "test_f1": round(float(f1_score(y_test, preds)), 4),
        }
        results[name] = metrics
        logger.info(f"{name} -> {metrics}")

        if metrics["test_f1"] > best_f1:
            best_f1 = metrics["test_f1"]
            best_name = name
            best_model = model

    logger.info(f"Best model: {best_name} (test F1 = {best_f1})")
    return best_name, best_model, results
