from rag import tools


def _row(ward, htsi, t_max=38.0):
    return {"ward": ward, "peak_htsi": htsi, "t_max": t_max, "band": "x",
            "peak_hour_local": 14.0, "peak_wbgt": 30.0, "min_work_fraction": 0.5}


def _fake(monkeypatch, rows):
    monkeypatch.setattr(tools, "_day_rows",
                        lambda day: ({"source": "test"}, "2026-05-01", rows))


def test_unknown_ward_returns_error(monkeypatch):
    _fake(monkeypatch, [_row("Odhav", 50.0)])
    assert "error" in tools.get_ward_forecast("Mumbai")


def test_missing_htsi_is_not_called_safe(monkeypatch):
    _fake(monkeypatch, [_row("Odhav", float("nan"))])
    out = tools.get_ward_forecast("Odhav")
    assert out["peak_htsi"] is None and out["heat_stress_alert"] is None


def test_missing_day_says_do_not_guess(monkeypatch):
    _fake(monkeypatch, None)
    assert "error" in tools.highest_risk_wards()
