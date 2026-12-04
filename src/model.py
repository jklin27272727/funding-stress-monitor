"""Pure calculations. No network access here, so everything can be tested."""
import numpy as np
import pandas as pd

H = 20          # outcome window, trading days
LAG = 1         # SOFR for day t is published on the next business day
COMPONENTS = ["spread", "above_top", "dispersion", "volatility"]


# ---------- funding stress score ----------
def add_components(f):
    f = f.copy()
    f["spread"] = (100 * (f.sofr - f.effr)).round(6)
    f["above_top"] = (100 * (f.sofr - f.top)).round(6)
    f["dispersion"] = (100 * (f.p99 - f.p1)).round(6)
    f["volatility"] = f.above_top.diff().rolling(20).std()
    return f


def stress_score(f, window=504, min_obs=252, smooth=5):
    """Average trailing percentile of four components. Uses only past and current data."""
    s = f[COMPONENTS].rolling(smooth).mean()
    pct = s.rolling(window, min_periods=min_obs).rank(pct=True) * 100
    return pct, pct.mean(axis=1, skipna=False)


def regime(score):
    return "tight" if score >= 67 else "easy" if score <= 33 else "normal"


# ---------- bond pricing from zero-coupon curve (continuous compounding) ----------
def zero(curve, t, shift=0.0):
    """curve: 10 yields in decimal for 1..10 years; flat below one year."""
    return np.interp(t, np.arange(1, 11), curve) + shift


def price(curve, coupon, years, shift=0.0):
    t = np.arange(1, round(years * 2) + 1) / 2
    df = np.exp(-zero(curve, t, shift) * t)
    return 100 * (coupon / 2 * df.sum() + df[-1])


def par_yield(curve, years=10):
    t = np.arange(1, years * 2 + 1) / 2
    df = np.exp(-zero(curve, t) * t)
    return 2 * (1 - df[-1]) / df.sum()


def modified_duration(y, years=10):
    """Par bond, semiannual coupons."""
    return (1 - (1 + y / 2) ** (-2 * years)) / y


def effective(curve, coupon, years=10, h=1e-4):
    p0, up, dn = (price(curve, coupon, years, s) for s in (0, h, -h))
    return (dn - up) / (2 * h * p0), (up + dn - 2 * p0) / (h * h * p0)


def one_year_return(curve, shift):
    """Buy the 10-year par bond, hold a year. Curve moves by `shift` right after purchase."""
    c = par_yield(curve)
    reinvest = np.exp(zero(curve, 0.5, shift) * 0.5)
    end = price(curve, c, 9, shift) + 100 * c / 2 * (reinvest + 1)
    return end / 100 - 1


def breakeven_shift(curve):
    """Rise in yields at which the 10-year only matches the 1-year bill."""
    bill = np.exp(curve[0]) - 1
    lo, hi = -0.05, 0.05
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if one_year_return(curve, mid) > bill else (lo, mid)
    return (lo + hi) / 2


# ---------- testing the signal ----------
def outcomes(d):
    """Outcome for day t starts at t+LAG, when the score is actually known."""
    a, b = d.shift(-LAG), d.shift(-LAG - H)
    o = pd.DataFrame(index=d.index)
    fut = pd.concat([d.spread.shift(-LAG - k) for k in range(1, H + 1)], axis=1)
    o["spread_next"] = fut.mean(axis=1, skipna=False)
    o["y10_chg"] = 100 * (b.y10 - a.y10)
    o["tp10_chg"] = 100 * (b.tp10 - a.tp10)
    o["spx_ret"] = 100 * (b.spx / a.spx - 1)
    r = np.log(d.spx).diff()
    fr = pd.concat([r.shift(-LAG - k) for k in range(1, H + 1)], axis=1)
    o["spx_vol"] = 100 * np.sqrt(252) * fr.std(axis=1, skipna=False)
    return o


def walk_forward(x, y, base=None, start=252, step=H):
    """Refit on data known at each date. Returns out-of-sample R2 versus the baseline."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rows = []
    for i in range(start + H + LAG, len(x), step):
        if np.isnan(x[i]) or np.isnan(y[i]):
            continue
        tr = slice(0, i - H - LAG + 1)
        ok = ~np.isnan(x[tr]) & ~np.isnan(y[tr])
        if ok.sum() < start:
            continue
        b, a = np.polyfit(x[tr][ok], y[tr][ok], 1)
        bl = y[tr][ok].mean() if base is None else np.asarray(base, float)[i]
        rows.append((a + b * x[i], bl, y[i]))
    if len(rows) < 10:
        return {"n": len(rows), "r2": None}
    m = np.array(rows)
    sse, ssb = ((m[:, 2] - m[:, 0]) ** 2).sum(), ((m[:, 2] - m[:, 1]) ** 2).sum()
    return {"n": len(m), "r2": float(1 - sse / ssb)}


def tight_minus_easy(score, y, block=60, reps=2000, seed=7):
    """Difference in means with a moving-block bootstrap 95% range (windows overlap)."""
    ok = (~np.isnan(score)) & (~np.isnan(y))
    s, v = np.asarray(score)[ok], np.asarray(y)[ok]
    diff = lambda s, v: v[s >= 67].mean() - v[s <= 33].mean()
    rng, n, out = np.random.default_rng(seed), len(s), []
    for _ in range(reps):
        st = rng.integers(0, n - block + 1, int(np.ceil(n / block)))
        ix = (st[:, None] + np.arange(block)).ravel()[:n]
        if (s[ix] >= 67).any() and (s[ix] <= 33).any():
            out.append(diff(s[ix], v[ix]))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {"diff": float(diff(s, v)), "lo": float(lo), "hi": float(hi)}


def episodes(score, level=67, gap=20):
    """Separate tight periods: runs above `level` split by at least `gap` calm days."""
    ix = np.flatnonzero(np.asarray(score) >= level)
    return int(len(ix) > 0) + int((np.diff(ix) > gap).sum())
