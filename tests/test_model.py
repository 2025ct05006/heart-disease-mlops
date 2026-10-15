import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from src.train import build_pipeline


def _data():
    df = pd.read_csv("data/processed/heart_clean.csv")
    return df.drop(columns="target"), df["target"]


def test_pipeline_trains_and_predicts_sensibly():
    X, y = _data()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=0)
    pipe = build_pipeline(RandomForestClassifier(random_state=0))
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    assert set(pipe.predict(X_te)) <= {0, 1}
    assert ((proba >= 0) & (proba <= 1)).all()
    assert roc_auc_score(y_te, proba) > 0.75


def test_pipeline_tolerates_unseen_category():
    X, y = _data()
    pipe = build_pipeline(RandomForestClassifier(random_state=0)).fit(X, y)
    row = X.iloc[[0]].copy()
    row["cp"] = 9  # category never seen in training
    assert pipe.predict(row).shape == (1,)
