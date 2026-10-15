"""Download the UCI Heart Disease dataset to data/raw/."""
import pathlib
from ucimlrepo import fetch_ucirepo

RAW = pathlib.Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

heart = fetch_ucirepo(id=45)
df = heart.data.features.copy()
df["target"] = heart.data.targets      # original 'num' column, values 0-4
df.to_csv(RAW / "heart_raw.csv", index=False)
print(f"Saved {df.shape} -> {RAW / 'heart_raw.csv'}")
