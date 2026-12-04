"""Download and check each source. If one fails, the last good copy is used."""
import datetime as dt, io, pathlib
import pandas as pd, requests

RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"
UA = {"User-Agent": "Mozilla/5.0"}
NYFED = "https://markets.newyorkfed.org/api/rates/{}/search.json?startDate={}&endDate={}"
ACM = "https://www.newyorkfed.org/medialibrary/media/research/data_indicators/ACMTermPremium.xls"
SPX = "https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC?range=10y&interval=1d"


def get(url):
    r = requests.get(url, headers=UA, timeout=90); r.raise_for_status(); return r


def rates(path, cols):
    rows = get(NYFED.format(path, "2018-04-02", dt.date.today())).json()["refRates"]
    d = pd.DataFrame(rows)
    d["date"] = pd.to_datetime(d.effectiveDate)
    return d.set_index("date")[list(cols)].rename(columns=cols).apply(pd.to_numeric, errors="coerce").dropna().sort_index()


def sofr():
    return rates("secured/sofr", {"percentRate": "sofr", "percentPercentile1": "p1",
                                  "percentPercentile99": "p99", "volumeInBillions": "volume"})


def effr():
    return rates("unsecured/effr", {"percentRate": "effr", "targetRateFrom": "bottom", "targetRateTo": "top"})


def acm():
    d = pd.read_excel(io.BytesIO(get(ACM).content), sheet_name="ACM Daily", engine="xlrd")
    d["date"] = pd.to_datetime(d.DATE, format="%d-%b-%Y")
    cols = {f"ACMY{i:02d}": f"y{i}" for i in range(1, 11)} | {"ACMTP10": "tp10", "ACMTP01": "tp1", "ACMRNY01": "exp1"}
    d = d.set_index("date")[list(cols)].rename(columns=cols).dropna().sort_index()
    return d[d.index >= "2018-04-02"].round(6)


def spx():
    r = get(SPX).json()["chart"]["result"][0]
    ix = pd.to_datetime(pd.Series(r["timestamp"]) + r["meta"]["gmtoffset"], unit="s").dt.normalize()
    d = pd.DataFrame({"spx": r["indicators"]["quote"][0]["close"]}, index=pd.DatetimeIndex(ix, name="date")).dropna()
    today = pd.Timestamp(dt.datetime.now(dt.timezone.utc).date())
    d = d[(d.index >= "2018-04-02") & (d.index < today)]      # completed days only
    return d[~d.index.duplicated(keep="last")].sort_index().round(2)


LIMITS = {"sofr": (-1, 15), "effr": (-1, 15), "acm": (-5, 20), "spx": (500, 100000)}
MAX_AGE = {"sofr": 6, "effr": 6, "acm": 12, "spx": 6}     # calendar days


def check(name, d, old=None):
    if len(d) < 1000: raise ValueError("too few rows")
    if d.index.duplicated().any(): raise ValueError("duplicate dates")
    if d.isna().any().any(): raise ValueError("missing values")
    if d.index[-1].date() > dt.date.today(): raise ValueError("date in the future")
    lo, hi = LIMITS[name]
    c = d.drop(columns=["volume"], errors="ignore")
    if ((c < lo) | (c > hi)).any().any(): raise ValueError("value out of range")
    if old is not None:
        if d.index[-1] < old.index[-1]: raise ValueError("newest date went backwards")
        if len(d) < 0.98 * len(old): raise ValueError("history shrank")


def load_all():
    RAW.mkdir(parents=True, exist_ok=True)
    data, status = {}, {}
    for name, fn in {"sofr": sofr, "effr": effr, "acm": acm, "spx": spx}.items():
        f = RAW / f"{name}.csv"
        old = pd.read_csv(f, index_col="date", parse_dates=True) if f.exists() else None
        try:
            d = fn(); check(name, d, old); d.to_csv(f); err = None
        except Exception as e:
            if old is None: raise
            d, err = old, f"{type(e).__name__}: {e}"[:160]
        age = (dt.date.today() - d.index[-1].date()).days
        data[name] = d
        status[name] = {"as_of": str(d.index[-1].date()), "ok": err is None and age <= MAX_AGE[name], "error": err}
    return data, status
