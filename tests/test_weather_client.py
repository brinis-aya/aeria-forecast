"""Open-Meteo client: no network, ``requests.get`` is replaced."""
import pandas as pd
import pytest
import requests

from aeria_forecast import weather


class Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


@pytest.fixture
def sleeps(monkeypatch):
    calls = []
    monkeypatch.setattr(weather.time, "sleep", calls.append)
    return calls


def answers(monkeypatch, *results):
    """Each call to requests.get consumes one result: an exception is raised, a payload is returned."""
    queue = list(results)

    def get(url, params, timeout):
        result = queue.pop(0)
        if isinstance(result, Exception):
            raise result
        return Response(result)

    monkeypatch.setattr(weather.requests, "get", get)


def location(suffix="", hours=2, **overrides):
    hourly = {"time": [f"2026-07-01T{h:02d}:00" for h in range(hours)]}
    hourly.update({v + suffix: [float(i)] * hours for i, v in enumerate(weather.VARS)})
    return {"hourly": {**hourly, **overrides}}


def test_get_retries_then_returns_a_list(monkeypatch, sleeps):
    answers(monkeypatch, requests.ConnectionError("down"), {"hourly": {}})
    assert weather._get("http://x", {}) == [{"hourly": {}}]  # a single location comes back as an object
    assert sleeps == [3]


def test_get_does_not_wait_after_the_last_failure(monkeypatch, sleeps):
    answers(monkeypatch, *[requests.ConnectionError("down")] * 4)
    with pytest.raises(RuntimeError, match="unreachable"):
        weather._get("http://x", {})
    assert sleeps == [3, 6, 9]


def test_frame_reads_the_suffixed_variables_in_point_order():
    df = weather._frame([location("_previous_day1"), location("_previous_day1")], ["rouen", "caen"], "_previous_day1")
    assert df["point"].tolist() == ["rouen", "rouen", "caen", "caen"]
    assert df["wind_speed_10m"].tolist() == [2.0] * 4
    assert str(df["time"].dt.tz) == "UTC"


def test_frame_turns_missing_values_into_nan():
    payload = location(temperature_2m=[None, 12.5])
    del payload["hourly"]["cloud_cover"]
    df = weather._frame([payload], ["rouen"], "")
    assert df["temperature_2m"].isna().tolist() == [True, False]
    assert df["cloud_cover"].isna().all()


def test_previous_day1_is_read_back_from_its_cache(monkeypatch, tmp_path):
    cache = tmp_path / "sub" / "weather.csv.gz"
    answers(monkeypatch, [location("_previous_day1") for _ in weather.POINTS])  # one answer only
    first = weather.fetch_previous_day1("2026-07-01", "2026-07-01", cache)
    again = weather.fetch_previous_day1("2026-07-01", "2026-07-01", cache)
    assert set(first["point"]) == set(weather.POINTS)
    pd.testing.assert_frame_equal(first, again, check_dtype=False)


def test_daily_drops_days_with_too_few_hours():
    t = pd.date_range("2026-07-01", periods=24 + 17, freq="h", tz="Europe/Paris").tz_convert("UTC")
    hourly = pd.DataFrame({"point": "caen", "time": t, **{v: 1.0 for v in weather.VARS}})
    assert weather.daily(hourly)["date"].tolist() == [pd.Timestamp("2026-07-01")]
