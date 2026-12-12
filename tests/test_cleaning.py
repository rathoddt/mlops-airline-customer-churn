import pandas as pd
import pytest

from churn.cleaning import clean, rename_encode_target
from churn.synthetic import make_raw


def test_clean_fixes_messy_values():
    out = clean(make_raw(50, messy=True))
    assert set(out["Gender"].dropna()) <= {"Male", "Female"}
    assert set(out["Class"]) <= {"Economy", "Eco Plus", "Business"}
    assert out.loc[0, "Flight Distance"] == 6566  # metres mis-entered as km
    assert out.loc[1, "Inflight wifi service"] == 0  # "Very Poor"
    assert out["Flight Distance"].dtype.kind == "i"


def test_clean_is_pure_and_idempotent():
    raw = make_raw(50, messy=True)
    before = raw.copy()
    once = clean(raw)
    pd.testing.assert_frame_equal(raw, before)
    pd.testing.assert_frame_equal(clean(once), once)


def test_unknown_gender_becomes_nan_not_error():
    df = make_raw(5)
    df.loc[0, "Gender"] = "???"
    assert pd.isna(clean(df).loc[0, "Gender"])


def test_target_encoding():
    out = rename_encode_target(make_raw(40))
    assert "satisfaction" not in out and set(out["cust_churn"]) == {0, 1}


def test_target_encoding_rejects_unknown_label():
    df = make_raw(5)
    df.loc[0, "satisfaction"] = "meh"
    with pytest.raises(ValueError):
        rename_encode_target(df)
