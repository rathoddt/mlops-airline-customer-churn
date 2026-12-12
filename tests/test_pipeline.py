import joblib
import pandas as pd

from churn.cleaning import rename_encode_target
from churn.config import FEATURES, TARGET, load_params
from churn.evaluate import compute_metrics
from churn.predict import predict_frame
from churn.synthetic import make_raw
from churn.train import fit_and_select


def _small_params():
    p = load_params()
    p["train"]["cv_folds"] = 3
    p["train"]["importance_repeats"] = 2
    p["train"]["models"]["random_forest"]["n_estimators"] = 30
    p["train"]["models"]["hist_gradient_boosting"]["max_iter"] = 30
    return p


def test_end_to_end_accepts_raw_messy_input(tmp_path):
    train = rename_encode_target(make_raw(500, seed=1, messy=True))
    res = fit_and_select(train[FEATURES], train[TARGET], _small_params())
    assert res["holdout_f1"] > 0.6
    assert set(res["importance"]) == set(FEATURES)

    # artifact round-trips and scores RAW (uncleaned) data -> no train/serve skew
    path = tmp_path / "m.joblib"
    joblib.dump(res["model"], path)
    model = joblib.load(path)
    new = make_raw(100, seed=2, messy=True, labeled=False)
    sub = predict_frame(model, new)
    assert list(sub.columns) == ["id", "cust_churn"]
    assert len(sub) == 100 and set(sub["cust_churn"]) <= {0, 1}


def test_seeded_training_is_reproducible():
    train = rename_encode_target(make_raw(400, seed=3))
    a = fit_and_select(train[FEATURES], train[TARGET], _small_params())
    b = fit_and_select(train[FEATURES], train[TARGET], _small_params())
    assert a["cv_f1"] == b["cv_f1"] and a["holdout_f1"] == b["holdout_f1"]


def test_metrics_shape():
    m = compute_metrics(pd.Series([0, 1, 1, 0]), [0, 1, 0, 0])
    assert m["confusion_matrix"] == [[2, 0], [1, 1]]
