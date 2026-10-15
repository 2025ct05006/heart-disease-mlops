"""Print/save a comparison table of all MLflow runs."""
import pathlib

import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(experiment_names=["heart-disease"])

cols = ["tags.mlflow.runName",
        "metrics.cv_accuracy", "metrics.cv_precision",
        "metrics.cv_recall", "metrics.cv_roc_auc",
        "metrics.test_accuracy", "metrics.test_precision",
        "metrics.test_recall", "metrics.test_roc_auc"]
table = (runs[cols]
         .rename(columns=lambda c: c.split(".")[-1])
         .sort_values("cv_roc_auc", ascending=False)
         .round(3))

pathlib.Path("models").mkdir(exist_ok=True)
table.to_csv("models/run_summary.csv", index=False)
print(table.to_string(index=False))
