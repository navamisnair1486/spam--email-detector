"""Text cleaning + TF-IDF vectorization."""
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import config
from src.utils.text_cleaning import clean_text
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        preprocessor=clean_text,
        max_features=config.TFIDF_MAX_FEATURES,
        ngram_range=config.TFIDF_NGRAM_RANGE,
        sublinear_tf=True,
    )


def fit_transform(vectorizer: TfidfVectorizer, X_train):
    logger.info("Fitting TF-IDF vectorizer on training data")
    return vectorizer.fit_transform(X_train)


def transform(vectorizer: TfidfVectorizer, X):
    return vectorizer.transform(X)
