"""Data loading and cleaning for the heart disease dataset."""
import logging
import pathlib

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

RAW_PATH = "data/raw/heart_raw.csv"
CLEAN_PATH = "data/processed/heart_clean.csv"


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    """Read the raw CSV."""
    return pd.read_csv(path)


def binarize_target(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with target 0 = no disease, 1 = disease (original 1-4)."""
    out = df.copy()
    out["target"] = (out["target"] > 0).astype(int)
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate rows and rows with missing values, logging each step."""
    n0 = len(df)
    out = df.drop_duplicates()
    log.info("Dropped %d duplicate rows", n0 - len(out))

    n1 = len(out)
    out = out.dropna()
    log.info("Dropped %d rows with missing values (ca/thal)", n1 - len(out))

    # ca and thal were float only because of the NaNs
    out = out.astype({"ca": int, "thal": int})
    return out.reset_index(drop=True)


def main() -> None:
    df = binarize_target(load_raw())
    df = clean(df)
    pathlib.Path(CLEAN_PATH).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    log.info("Saved %d rows, %d columns to %s", len(df), df.shape[1], CLEAN_PATH)
    log.info("Class balance:\n%s", df["target"].value_counts().to_string())


if __name__ == "__main__":
    main()
