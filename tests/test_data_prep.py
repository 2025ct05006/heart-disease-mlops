import pandas as pd
from src import data_prep


def _frame():
    return pd.DataFrame({
        "age": [50, 60, 60, 45],
        "ca": [0.0, 1.0, 1.0, None],
        "thal": [3.0, 7.0, 7.0, 3.0],
        "target": [0, 2, 2, 4],
    })


def test_binarize_target_maps_1_to_4_to_disease():
    out = data_prep.binarize_target(_frame())
    assert out["target"].tolist() == [0, 1, 1, 0]  # intentionally wrong


def test_binarize_target_does_not_mutate_input():
    df = _frame()
    data_prep.binarize_target(df)
    assert df["target"].tolist() == [0, 2, 2, 4]


def test_clean_drops_duplicates_and_missing():
    out = data_prep.clean(data_prep.binarize_target(_frame()))
    assert len(out) == 2
    assert not out.isna().any().any()
    assert out["ca"].dtype.kind == "i"


def test_full_pipeline_on_real_data():
    df = data_prep.clean(data_prep.binarize_target(data_prep.load_raw()))
    assert len(df) == 297
    assert set(df["target"].unique()) == {0, 1}
    assert not df.isna().any().any()
