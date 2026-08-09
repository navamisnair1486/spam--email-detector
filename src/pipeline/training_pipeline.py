"""End-to-end training pipeline.

Usage:
    python -m src.pipeline.training_pipeline
"""
import json
import os
import joblib

from src.config import config
from src.components import data_ingestion, data_transformation, model_trainer
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run():
    os.makedirs(config.ARTIFACTS_DIR, exist_ok=True)

    df = data_ingestion.load_data()
    X_train, X_test, y_train, y_test = data_ingestion.split_data(df)

    vectorizer = data_transformation.build_vectorizer()
    X_train_vec = data_transformation.fit_transform(vectorizer, X_train)
    X_test_vec = data_transformation.transform(vectorizer, X_test)

    best_name, best_model, all_results = model_trainer.train_and_select_best(
        X_train_vec, y_train, X_test_vec, y_test
    )

    joblib.dump(best_model, config.MODEL_PATH)
    joblib.dump(vectorizer, config.VECTORIZER_PATH)

    report = {"best_model": best_name, "results": all_results}
    with open(config.METRICS_PATH, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Saved model -> {config.MODEL_PATH}")
    logger.info(f"Saved vectorizer -> {config.VECTORIZER_PATH}")
    logger.info(f"Saved metrics -> {config.METRICS_PATH}")
    return report


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2))
