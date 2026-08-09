"""Loads the raw dataset and splits it into train/test sets."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_data() -> pd.DataFrame:
    logger.info(f"Loading dataset from {config.DATA_PATH}")
    df = pd.read_csv(config.DATA_PATH)
    df = df.dropna(subset=["text", "label"]).drop_duplicates(subset=["text"])
    df["target"] = (df["label"].str.lower() == "spam").astype(int)
    logger.info(f"Loaded {len(df)} rows after cleaning ({df['target'].sum()} spam / {len(df) - df['target'].sum()} ham)")
    return df


def split_data(df: pd.DataFrame):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["target"],
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=df["target"],
    )
    logger.info(f"Split into {len(X_train)} train / {len(X_test)} test rows")
    return X_train, X_test, y_train, y_test
