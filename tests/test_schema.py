import pytest

pytest.importorskip("pandera")

from pandera.errors import SchemaErrors  # noqa: E402

from churn.cleaning import clean, rename_encode_target  # noqa: E402
from churn.schema import validate_clean, validate_raw  # noqa: E402
from churn.synthetic import make_raw  # noqa: E402


def test_raw_accepts_messy_data():
    validate_raw(make_raw(50, messy=True))


def test_raw_rejects_duplicate_ids_and_bad_age():
    df = make_raw(10)
    df.loc[1, "id"] = df.loc[0, "id"]
    df.loc[2, "Age"] = 500
    with pytest.raises(SchemaErrors):
        validate_raw(df)


def test_clean_schema_passes_after_clean():
    validate_clean(clean(rename_encode_target(make_raw(50, messy=True))))


def test_clean_schema_rejects_uncleaned():
    with pytest.raises(SchemaErrors):
        validate_clean(make_raw(50, messy=True))
