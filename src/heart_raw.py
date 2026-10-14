import pandas as pd
df = pd.read_csv("data/raw/heart_raw.csv")
missing = df[df[["ca", "thal"]].isna().any(axis=1)]
print(missing)
print(missing["target"].value_counts())
print(len(missing), "rows with missing values")