"""The published metrics can be recomputed from the committed backtest."""
import json

import pandas as pd
import pytest
from dateutil.easter import easter

from aeria_forecast import data, features
from aeria_forecast.train import summarize

from .conftest import ROOT


@pytest.fixture(scope="module")
def recomputed():
    return summarize(data.load_csv(ROOT / "docs" / "backtest.csv.gz"))


@pytest.fixture(scope="module")
def published():
    return json.loads((ROOT / "docs" / "metrics.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("part", ["index", "index_le_havre", "accuracy_by_month", "confusion", "test_period"])
def test_published_index_metrics(recomputed, published, part):
    assert json.loads(json.dumps(recomputed[part])) == published[part]


@pytest.mark.parametrize("part", ["regression", "regression_le_havre"])
def test_published_regression_metrics(recomputed, published, part):
    keys = ["method", "pollutant"]
    got, want = (pd.DataFrame(m[part]).set_index(keys) for m in (recomputed, published))
    # the committed backtest is rounded to 0.01 µg/m³, so the recomputed errors move slightly
    pd.testing.assert_frame_equal(got, want, check_exact=False, atol=2e-3, rtol=0)


@pytest.mark.parametrize("year", sorted(set(features.HOLIDAYS.year)))
def test_public_holidays_of_each_year(year):
    fixed = [pd.Timestamp(f"{year}-{d}") for d in
             ("01-01", "05-01", "05-08", "07-14", "08-15", "11-01", "11-11", "12-25")]
    moving = [pd.Timestamp(easter(year)) + pd.Timedelta(days=n) for n in (1, 39, 50)]  # Easter, Ascension, Whit
    assert set(features.HOLIDAYS[features.HOLIDAYS.year == year]) == set(fixed + moving)
