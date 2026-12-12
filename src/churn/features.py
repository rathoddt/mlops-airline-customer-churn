"""Model pipelines. clean() lives *inside* the pipeline so the saved artifact takes raw input."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from .cleaning import clean
from .config import CAT_COLS, NUM_COLS


def build_preprocessor() -> ColumnTransformer:
    cat = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    num = SimpleImputer(strategy="median")
    return ColumnTransformer([("cat", cat, CAT_COLS), ("num", num, NUM_COLS)])


def build_models(model_params: dict, seed: int) -> dict:
    rf = dict(model_params.get("random_forest", {}))
    hgb = dict(model_params.get("hist_gradient_boosting", {}))
    return {
        "random_forest": RandomForestClassifier(random_state=seed, **rf),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=seed, **hgb),
    }


def build_pipeline(model) -> Pipeline:
    return Pipeline(
        [
            ("clean", FunctionTransformer(clean, validate=False)),
            ("pre", build_preprocessor()),
            ("clf", model),
        ]
    )
