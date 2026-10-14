import pandas as pd
df = pd.read_csv("data/raw/heart_raw.csv")
df.info()
print(df.head())
print(df.isna().sum())
print(df["target"].value_counts())