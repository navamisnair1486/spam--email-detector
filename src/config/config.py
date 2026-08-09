"""Central configuration: paths, hyperparameters, constants."""
import os

# --- Paths -------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_PATH = os.path.join(ROOT_DIR, "data", "spam.csv")

ARTIFACTS_DIR = os.path.join(ROOT_DIR, "artifacts")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(ARTIFACTS_DIR, "vectorizer.pkl")
METRICS_PATH = os.path.join(ARTIFACTS_DIR, "metrics.json")

LOGS_DIR = os.path.join(ROOT_DIR, "logs")

# --- Training params -----------------------------------------------------
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5

# Candidate models evaluated during training; the best (by F1) is kept.
MODEL_CANDIDATES = ["logistic_regression", "linear_svm", "random_forest", "naive_bayes"]

TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE = (1, 2)
