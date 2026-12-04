import pathlib, sys
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import model as m, sources

FLAT = np.full(10, 0.05)

def test_par_bond_prices_at_100():
    c = np.linspace(.03, .05, 10)
    assert m.price(c, m.par_yield(c), 10) == pytest.approx(100)

def test_flat_curve_par_yield():
    assert m.par_yield(FLAT) == pytest.approx(2 * (np.exp(.025) - 1))

def test_durations_agree_on_flat_curve():
    y = m.par_yield(FLAT); d, _ = m.effective(FLAT, y)
    # continuous shift gives Macaulay duration = modified * (1 + y/2)
    assert d == pytest.approx(m.modified_duration(y) * (1 + y / 2), rel=1e-5)

def test_convexity_improves_estimate():
    y = m.par_yield(FLAT); d, c = m.effective(FLAT, y); e = m.price(FLAT, y, 10, .01) / 100 - 1
    assert abs(-d * .01 + c * .00005 - e) < abs(-d * .01 - e)

def test_flat_curve_hold_equals_bill_and_breakeven_zero():
    assert m.one_year_return(FLAT, 0) == pytest.approx(np.exp(.05) - 1)
    assert m.breakeven_shift(FLAT) == pytest.approx(0, abs=1e-9)

def fake(n=900):
    r = np.random.default_rng(1); ix = pd.bdate_range("2018-04-02", periods=n)
    s = 2 + r.normal(0, .03, n)
    return m.add_components(pd.DataFrame({"sofr": s, "effr": 2., "top": 2.1, "p1": s - .05, "p99": s + r.uniform(.05, .2, n)}, index=ix))

def test_score_never_uses_future():
    f = fake(); _, a = m.stress_score(f); g = f.copy(); g.iloc[700:, :] = 99; _, b = m.stress_score(g)
    pd.testing.assert_series_equal(a.iloc[:700], b.iloc[:700])
    assert a.dropna().between(0, 100).all()

def test_outcome_starts_after_publication():
    f = fake(); f["y10"] = np.arange(len(f)) / 100; f["tp10"] = 0.; f["spx"] = 100.
    f["spread"] = np.arange(len(f), dtype=float); o = m.outcomes(f)
    assert o.spread_next.iloc[0] == pytest.approx(np.mean(range(2, 22)))
    assert o.y10_chg.iloc[0] == pytest.approx(20) and o.y10_chg.iloc[-21:].isna().all()

def test_walk_forward_ignores_unknown_outcomes():
    r = np.random.default_rng(2); x = r.normal(size=800); y = r.normal(size=800)
    assert m.walk_forward(x, y)["r2"] < .1
    assert m.walk_forward(x, 2 * x)["r2"] > .99

def test_episodes():
    s = np.zeros(200); s[10:15] = 80; s[20:22] = 80; s[100] = 80
    assert m.episodes(s) == 2

def test_bad_data_rejected():
    ix = pd.bdate_range("2018-04-02", periods=1200); d = pd.DataFrame({"effr": 2.}, index=ix); sources.check("effr", d)
    with pytest.raises(ValueError): sources.check("effr", d.iloc[:-5], d)
    with pytest.raises(ValueError): sources.check("effr", d * 50)
