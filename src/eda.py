"""EDA figures for the cleaned heart disease data -> screenshots/eda/."""
import pathlib

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

OUT = pathlib.Path("screenshots/eda")
OUT.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

df = pd.read_csv("data/processed/heart_clean.csv")
numeric = ["age", "trestbps", "chol", "thalach", "oldpeak"]
categorical = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close()


# 1. Class balance
ax = sns.countplot(x="target", data=df)
ax.set_xticklabels(["No disease (0)", "Disease (1)"])
ax.set_title("Class balance")
for p in ax.patches:
    ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
save("01_class_balance.png")


# 2. Histograms of numeric features
df[numeric].hist(bins=20, figsize=(12, 7), edgecolor="black")
plt.suptitle("Distributions of numeric features")
save("02_histograms.png")


# 3. Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation heatmap")
save("03_correlation_heatmap.png")

# 4. Numeric features by target (boxplots)
fig, axes = plt.subplots(1, 5, figsize=(18, 4))
for ax, col in zip(axes, numeric):
    sns.boxplot(x="target", y=col, data=df, ax=ax)
    ax.set_title(col)
plt.suptitle("Numeric features by target")
save("04_boxplots_by_target.png")

# 5. Categorical features by target
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, col in zip(axes.ravel(), categorical):
    sns.countplot(x=col, hue="target", data=df, ax=ax)
    ax.set_title(col)
plt.suptitle("Categorical features by target")
save("05_categorical_by_target.png")

print(f"Saved 5 figures to {OUT}")
print(df.describe().T.round(2))
print("\nCorrelation with target:")
print(df.corr()["target"].drop("target").sort_values(ascending=False).round(3))
