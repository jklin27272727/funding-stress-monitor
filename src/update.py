"""Run daily: download, check, calculate, write docs/data.json."""
import datetime as dt, json, pathlib
import numpy as np, pandas as pd
import model as m, sources

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOG = ROOT / "data" / "forecast_log.csv"


def num(x, d=4):
    return None if x is None or not np.isfinite(x) else round(float(x), d) + 0.0


def build(data, status):
    f = m.add_components(data["sofr"].join(data["effr"], how="inner"))
    pct, score = m.stress_score(f); f["score"] = score
    acm, spx = data["acm"], data["spx"]
    d = f.join(acm, how="inner").join(spx, how="inner")
    o = m.outcomes(d)

    tests = []
    base = f.spread.rolling(5).mean().reindex(d.index)
    for k in ["spread_next", "spx_vol", "y10_chg", "tp10_chg", "spx_ret"]:
        b = base if k == "spread_next" else None
        g = {r: num(o[k][d.score.apply(lambda s: np.isfinite(s) and m.regime(s) == r)].mean(), 2) for r in ("easy", "normal", "tight")}
        tests.append({"key": k, "means": g} | {a: num(v, 2) for a, v in m.tight_minus_easy(d.score.values, o[k].values).items()}
                     | {"oos_" + a: num(v, 3) for a, v in m.walk_forward(d.score, o[k], b).items()})
    valid = d.score.dropna()

    # forecast log: one locked forecast per month, graded later
    x, y = d.score.values, o.spread_next.values
    ok = np.isfinite(x) & np.isfinite(y)
    b1, a1 = np.polyfit(x[ok], y[ok], 1)
    last = f.dropna(subset=["score"]).iloc[-1]; last_date = f.dropna(subset=["score"]).index[-1]
    log = pd.read_csv(LOG, dtype={"date": str}) if LOG.exists() else pd.DataFrame(columns=["date", "score", "model", "baseline", "actual"])
    if not (log.date.astype(str).str[:7] == str(last_date)[:7]).any() and status["sofr"]["ok"] and status["effr"]["ok"]:
        log.loc[len(log)] = [str(last_date.date()), round(last.score, 1), round(a1 + b1 * last.score, 2),
                             round(f.spread.rolling(5).mean().loc[last_date], 2), np.nan]
    for i in log.index[log.actual.isna()]:
        fut = f.spread[f.index > log.date[i]].iloc[m.LAG:m.LAG + m.H]
        if len(fut) == m.H: log.loc[i, "actual"] = round(fut.mean(), 2)
    log.to_csv(LOG, index=False)

    # bond
    a = acm.iloc[-1]; curve = a[[f"y{i}" for i in range(1, 11)]].values.astype(float) / 100
    c = m.par_yield(curve); D, C = m.effective(curve, c)
    bill = np.exp(curve[0]) - 1
    scen = [{"bp": s, "exact": num(m.price(curve, c, 10, s / 1e4) - 100, 2),
             "duration": num(-D * s / 100, 2), "dur_conv": num(100 * (-D * s / 1e4 + C * (s / 1e4) ** 2 / 2), 2),
             "year": num(100 * m.one_year_return(curve, s / 1e4), 2)} for s in (-100, -50, -25, 0, 25, 50, 100)]
    ac = acm[acm.index >= "2018-04-02"]
    pars = np.array([m.par_yield(r / 100) for r in ac[[f"y{i}" for i in range(1, 11)]].values])
    hist = pd.DataFrame({"par": 100 * pars, "tp": ac.tp10, "dur": m.modified_duration(pars)}, index=ac.index)

    t10 = f.tail(10)
    exp_gap = 100 * (a.exp1 - last.sofr)
    checks = {"tight": [["Stress score is 67 or higher", bool(last.score >= 67)],
                        ["SOFR was above the Fed's top rate on 3+ of the last 10 days", bool((t10.above_top > 0).sum() >= 3)],
                        ["SOFR is 10+ bp above the fed funds rate", bool(last.spread >= 10)]],
              "easy": [["Stress score is 33 or lower", bool(last.score <= 33)],
                       ["SOFR stayed below the Fed's top rate on all of the last 10 days", bool((t10.above_top < 0).all())],
                       ["SOFR is at or below the fed funds rate", bool(last.spread <= 0)]],
              "higher": [["Model expects the short rate to average 25+ bp above today's SOFR", bool(exp_gap >= 25)],
                         ["10-year term premium is above its one-year average", bool(a.tp10 > acm.tp10.tail(252).mean())],
                         ["10-year yield rose over the last 60 trading days", bool(hist.par.iloc[-1] > hist.par.iloc[-61])]]}
    prev = f.score.dropna()
    ser = lambda s, k=2: [num(v, k) for v in s]
    sc = f[f.score.notna()]
    out = {"updated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "status": status,
           "now": {"date": str(last_date.date()), "score": num(last.score, 0), "regime": m.regime(last.score),
                   "score_month_ago": num(prev.iloc[-22], 0), "sofr": num(last.sofr, 2), "effr": num(last.effr, 2), "top": num(last.top, 2), "bottom": num(last.bottom, 2),
                   "spread": num(last.spread, 1), "above_top": num(last.above_top, 1), "dispersion": num(last.dispersion, 1), "volatility": num(last.volatility, 2), "volume": num(last.volume, 0),
                   "days_above": int((t10.above_top > 0).sum()), "pct": {k: num(pct.loc[last_date, k], 0) for k in m.COMPONENTS}},
           "bond": {"date": str(acm.index[-1].date()), "y1": num(100 * curve[0], 2), "bill": num(100 * bill, 2), "par10": num(100 * c, 2), "tp10": num(a.tp10, 2), "exp1": num(a.exp1, 2), "tp1": num(a.tp1, 2),
                    "exp_gap": num(exp_gap, 0), "duration": num(D, 2), "mod_duration": num(m.modified_duration(c), 2), "convexity": num(C, 1), "breakeven": num(1e4 * m.breakeven_shift(curve), 0), "scenarios": scen},
           "tests": {"rows": tests, "start": str(valid.index[0].date()), "end": str(valid.index[-1].date()), "days": len(valid), "episodes": m.episodes(valid.values)},
           "checks": checks, "log": json.loads(log.to_json(orient="records")),
           "funding": {"d": [str(i.date()) for i in sc.index], "score": ser(sc.score, 1), "above": ser(sc.above_top, 1), "spread": ser(sc.spread, 1)},
           "curve": {"d": [str(i.date()) for i in hist.index], "par": ser(hist.par), "tp": ser(hist.tp), "dur": ser(hist.dur)}}
    (ROOT / "docs" / "data.json").write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    return out


if __name__ == "__main__":
    r = build(*sources.load_all())
    print(json.dumps({k: r[k] for k in ("updated", "status", "now", "bond", "tests", "checks", "log")}, indent=1))
