"""Data sources of the service: committed dataset and warehouse (both without network or database)."""
from datetime import date, timedelta

import pandas as pd
import pytest

from aeria_forecast import data, service, weather
from aeria_forecast.service import CsvSource, Forecaster, WarehouseSource, default_source

from .conftest import ROOT


@pytest.fixture(scope="module")
def csv_source():
    return CsvSource(ROOT)


def no_network(*args, **kwargs):
    raise AssertionError("network call")


def hourly_weather(start, end):
    """Constant weather for every UTC hour from ``start`` to ``end`` (both included), like Open-Meteo."""
    t = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h", tz="UTC")
    return pd.concat([pd.DataFrame({"point": p, "time": t, **{v: 1.0 for v in weather.VARS}})
                      for p in weather.POINTS])


def warehouse(monkeypatch, start, end, calls=None):
    """Warehouse with NO2 = 30 at station A for every UTC hour of [start, end)."""
    t = pd.date_range(start, end, freq="h", tz="UTC", inclusive="left")
    rows = pd.DataFrame({"ts_utc": t, "station_code": "A", "pollutant": "no2", "value": 30.0})

    def load_hourly(dw_url, lo, hi):
        if calls is not None:
            calls.append((lo, hi))
        return rows[(rows["ts_utc"] >= pd.Timestamp(lo, tz="UTC")) & (rows["ts_utc"] < pd.Timestamp(hi, tz="UTC"))]

    monkeypatch.setattr(data, "load_hourly", load_hourly)
    return WarehouseSource("postgresql://unused")


def test_default_forecast_of_the_offline_demo_needs_no_network(monkeypatch, csv_source):
    monkeypatch.setattr(service, "live_weather", no_network)
    forecasts = Forecaster.load(ROOT / "models" / "aeria-forecast.joblib", csv_source).forecast()
    assert len(forecasts) >= 30
    assert {f.issue_date for f in forecasts} == {csv_source.latest_complete_day()}


def test_csv_source_asks_open_meteo_beyond_its_dataset(monkeypatch, csv_source):
    monkeypatch.setattr(service, "live_weather", lambda issue: f"live {issue}")
    last = csv_source.weather["date"].max().date()
    assert csv_source.weather_daily(last) == f"live {last}"


def test_warehouse_days_are_complete_local_days(monkeypatch):
    calls = []
    source = warehouse(monkeypatch, "2026-06-25", "2026-07-10", calls)
    d = source.daily_table(date(2026, 7, 1), date(2026, 7, 3))
    assert calls == [("2026-06-30", "2026-07-05")]
    assert d["date"].dt.day.tolist() == [1, 2, 3]
    assert d["n_hours"].tolist() == [24, 24, 24]


def test_warehouse_latest_day_ignores_the_day_in_progress(monkeypatch):
    today = date.today()
    # data stops at 10:00 UTC today: at most 12 local hours, below the 18 required
    source = warehouse(monkeypatch, today - timedelta(days=8), pd.Timestamp(today) + pd.Timedelta(hours=10))
    assert source.latest_complete_day() == today - timedelta(days=1)


def test_empty_warehouse_is_reported(monkeypatch):
    source = warehouse(monkeypatch, "2020-01-01", "2020-01-02")
    with pytest.raises(LookupError, match="no recent data"):
        source.latest_complete_day()


def test_replayed_weather_covers_both_local_days_entirely(monkeypatch):
    fetched = []

    def previous_runs(start, end):
        fetched.append(hourly_weather(start, end))
        return fetched[-1]

    monkeypatch.setattr(weather, "fetch_previous_day1", previous_runs)
    monkeypatch.setattr(weather, "fetch_forecast", no_network)
    days = service.live_weather(date(2026, 7, 1))["date"]
    assert {pd.Timestamp("2026-07-01"), pd.Timestamp("2026-07-02")} <= set(days)
    local = fetched[0]["time"].dt.tz_convert(weather.TZ)
    assert local.min() <= pd.Timestamp("2026-07-01 00:00", tz=weather.TZ)
    assert local.max() >= pd.Timestamp("2026-07-02 23:00", tz=weather.TZ)


def test_recent_weather_uses_the_regular_forecast(monkeypatch):
    today = date.today()
    monkeypatch.setattr(weather, "fetch_previous_day1", no_network)
    monkeypatch.setattr(weather, "fetch_forecast",
                        lambda forecast_days: hourly_weather(today, today + timedelta(days=forecast_days - 1)))
    past = hourly_weather(today - timedelta(days=2), today)
    payload = [{"hourly": {"time": g["time"].dt.strftime("%Y-%m-%dT%H:%M").tolist(),
                           **{v: g[v].tolist() for v in weather.VARS}}}
               for _, g in past.groupby("point", sort=False)]
    monkeypatch.setattr(weather, "_get", lambda url, params: payload)
    out = service.live_weather(today - timedelta(days=1))
    # 1 mm every hour: hours present in both answers must be counted once (25 h at most, DST change)
    assert out["precip_sum"].max() <= 25
    assert set(out["point"]) == set(weather.POINTS)
    assert {pd.Timestamp(today - timedelta(days=1)), pd.Timestamp(today)} <= set(out["date"])


def test_default_source_depends_on_the_warehouse_url():
    assert isinstance(default_source(ROOT, "postgresql://unused"), WarehouseSource)
    assert type(default_source(ROOT, None)) is CsvSource
