"""Train heart-disease classifiers, track everything in MLflow."""
import json
import pathlib

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA = "data/processed/heart_clean.csv"
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL = ["cp", "restecg", "slope", "thal"]
BINARY = ["sex", "fbs", "exang"]


def build_pipeline(estimator):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("bin", "passthrough", BINARY),
    ])
    return Pipeline([("prep", pre), ("model", estimator)])


EXPERIMENTS = [
    ("logreg_baseline", LogisticRegression(max_iter=1000, random_state=SEED), {}),
    ("logreg_tuned", LogisticRegression(max_iter=1000, random_state=SEED),
     {"model__C": [0.01, 0.1, 1, 10, 100], "model__penalty": ["l2"]}),
    ("rf_baseline", RandomForestClassifier(random_state=SEED), {}),
    ("rf_tuned", RandomForestClassifier(random_state=SEED),
     {"model__n_estimators": [100, 200, 400],
      "model__max_depth": [3, 5, 8, None],
      "model__min_samples_leaf": [1, 3, 5]}),
]


def main():
    df = pd.read_csv(DATA)
    X, y = df.drop(columns="target"), df["target"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"accuracy": "accuracy", "precision": "precision",
               "recall": "recall", "roc_auc": "roc_auc"}

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("heart-disease")
    results = {}

    for name, est, grid in EXPERIMENTS:
        pipe = build_pipeline(est)
        with mlflow.start_run(run_name=name):
            if grid:
                search = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc")
                search.fit(X_tr, y_tr)
                pipe = search.best_estimator_
                mlflow.log_params({k: str(v) for k, v in search.best_params_.items()})
            mlflow.log_param("model_type", type(est).__name__)
            mlflow.log_param("tuned", bool(grid))

            cvr = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring)
            cv_m = {f"cv_{m}": cvr[f"test_{m}"].mean() for m in scoring}
            cv_m.update({f"cv_{m}_std": cvr[f"test_{m}"].std() for m in scoring})
            mlflow.log_metrics(cv_m)

            pipe.fit(X_tr, y_tr)
            pred = pipe.predict(X_te)
            proba = pipe.predict_proba(X_te)[:, 1]
            test_m = {"test_accuracy": accuracy_score(y_te, pred),
                      "test_precision": precision_score(y_te, pred),
                      "test_recall": recall_score(y_te, pred),
                      "test_f1": f1_score(y_te, pred),
                      "test_roc_auc": roc_auc_score(y_te, proba)}
            mlflow.log_metrics(test_m)

            fig, ax = plt.subplots()
            RocCurveDisplay.from_predictions(y_te, proba, ax=ax, name=name)
            mlflow.log_figure(fig, "roc_curve.png"); plt.close(fig)
            fig, ax = plt.subplots()
            ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax)
            mlflow.log_figure(fig, "confusion_matrix.png"); plt.close(fig)

            mlflow.sklearn.log_model(
                pipe, "model",
                signature=infer_signature(X_te, pred),
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )
            results[name] = {"pipe": pipe, **cv_m, **test_m}
            print(f"{name:16s} cv_auc={cv_m['cv_roc_auc']:.3f} "
                  f"test_auc={test_m['test_roc_auc']:.3f} "
                  f"test_recall={test_m['test_recall']:.3f}")

    # Selection rule: highest CV ROC-AUC, but prefer the simpler model if
    # within TOL, since the difference is inside fold-to-fold noise.
    TOL = 0.008
    simplicity = ["logreg_tuned", "logreg_baseline", "rf_baseline", "rf_tuned"]
    top = max(r["cv_roc_auc"] for r in results.values())
    best = next(n for n in simplicity if results[n]["cv_roc_auc"] >= top - TOL)
    pathlib.Path("models").mkdir(exist_ok=True)
    joblib.dump(results[best]["pipe"], "models/final_model.joblib")
    summary = {k: float(v) for k, v in results[best].items() if k != "pipe"}
    summary["selected_model"] = best
    pathlib.Path("models/final_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSelected (best CV ROC-AUC): {best} -> models/final_model.joblib")


if __name__ == "__main__":
    main()
