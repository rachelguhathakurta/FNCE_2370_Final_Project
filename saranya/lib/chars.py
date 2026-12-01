"""Stock characteristics, measured with information available at month-end t."""

import numpy as np
import pandas as pd

import config as C
from lib.options import read


def ym(dates):
    return pd.to_datetime(dates).dt.to_period("M")


def month_index(periods):
    """Integer month counter (year*12 + month) so calendar lags are exact."""
    return (periods.dt.year * 12 + periods.dt.month).astype(int)


# ----------------------------------------------------------------------------- CRSP daily

def daily_measures():
    """IVOL (FF3 residual sd, month t), RV1, MAX5, Amihud, and sums for RV12."""
    ff = read("ff_daily")[["date", "mktrf", "smb", "hml", "rf"]]
    out = []
    for f in sorted(C.RAW.glob("crsp_dsf_*.parquet")):
        d = pd.read_parquet(f, columns=["permno", "date", "ret", "prc", "vol"])
        d["date"] = pd.to_datetime(d.date)
        d = d.dropna(subset=["ret"]).merge(ff, on="date", how="inner")
        d["ym"] = d.date.dt.to_period("M")
        d["y"] = d.ret - d.rf
        X = ["one", "mktrf", "smb", "hml"]
        d["one"] = 1.0
        prods = {}
        for i, a in enumerate(X):
            for b in X[i:]:
                prods[f"{a}*{b}"] = d[a] * d[b]
            prods[f"{a}*y"] = d[a] * d.y
        prods["y*y"] = d.y * d.y
        prods["r"] = d.ret
        prods["r2"] = d.ret ** 2
        dv = d.prc.abs() * d.vol
        prods["illiq"] = np.where(dv > 0, d.ret.abs() / dv * 1e6, np.nan)
        P = pd.DataFrame(prods)
        P["permno"], P["ym"] = d.permno.values, d.ym.values
        g = P.groupby(["permno", "ym"])
        S = g.sum(min_count=1)
        S["n"] = g.size()
        S["illiq_n"] = g.illiq.count()
        S["AMIHUD"] = S.illiq / S.illiq_n
        # top-5 daily returns
        d = d.sort_values(["permno", "ym", "ret"], ascending=[True, True, False])
        d["rank"] = d.groupby(["permno", "ym"]).cumcount()
        S["MAX5"] = d[d["rank"] < 5].groupby(["permno", "ym"]).ret.mean()
        # batched OLS for IVOL
        k = len(X)
        XtX = np.zeros((len(S), k, k))
        Xty = np.zeros((len(S), k))
        for i, a in enumerate(X):
            for j, b in enumerate(X):
                key = f"{a}*{b}" if f"{a}*{b}" in S else f"{b}*{a}"
                XtX[:, i, j] = S[key].values
            Xty[:, i] = S[f"{a}*y"].values
        beta = np.einsum("nij,nj->ni", np.linalg.pinv(XtX), Xty)
        ssr = S["y*y"].values - np.einsum("ni,ni->n", beta, Xty)
        n = S.n.values
        with np.errstate(invalid="ignore", divide="ignore"):
            ivol = np.sqrt(np.maximum(ssr, 0) / (n - k) * 252)
            rv1 = np.sqrt((S.r2 - S.r ** 2 / n) / (n - 1) * 252)
        S["IVOL"] = np.where(n >= C.MIN_IVOL_OBS, ivol, np.nan)
        S["RV1"] = np.where(n >= C.MIN_IVOL_OBS, rv1, np.nan)
        out.append(S[["n", "r", "r2", "IVOL", "RV1", "MAX5", "AMIHUD"]].reset_index())
        print(f"  daily measures {f.stem}: {len(S):,} stock-months", flush=True)
    m = pd.concat(out, ignore_index=True)
    m = m.groupby(["permno", "ym"], as_index=False).first()   # guard year-file overlap
    # RV12: daily return sd over months t-11..t, from monthly sums (>= 9 months of data)
    m["mi"] = month_index(m.ym)
    rolled = {}
    for col in ["n", "r", "r2"]:
        w = m.pivot(index="mi", columns="permno", values=col)
        w = w.reindex(range(w.index.min(), w.index.max() + 1))
        rolled[col] = w.rolling(12, min_periods=9).sum().stack()
    R = pd.DataFrame(rolled)
    R.index.names = ["mi", "permno"]
    R["RV12"] = np.sqrt((R.r2 - R.r ** 2 / R.n) / (R.n - 1) * 252)
    m = m.merge(R[["RV12"]].reset_index(), on=["mi", "permno"], how="left")
    return m[["permno", "ym", "IVOL", "RV1", "RV12", "MAX5", "AMIHUD"]]


# ----------------------------------------------------------------------------- CRSP monthly

def lag_by_months(df, col, k):
    """Value of `col` k months earlier for the same permno (exact calendar lag, gaps -> NaN)."""
    src = df[["permno", "mi", col]].copy()
    src["mi"] = src.mi + k
    return df[["permno", "mi"]].merge(src, on=["permno", "mi"], how="left")[col].values


def monthly_measures():
    m = read("crsp_msf").dropna(subset=["prc"]).copy()
    m["ym"] = ym(m.date)
    m = m.sort_values(["permno", "ym"]).drop_duplicates(["permno", "ym"], keep="last")
    m["mi"] = month_index(m.ym)
    m["PRC"] = m.prc.abs()
    m["ME"] = m.PRC * m.shrout / 1000.0                     # $ millions
    m["LN_ME"] = np.log(m.ME)
    m["LN_PRICE"] = np.log(m.PRC)
    m["RET_1"] = m.ret
    m["adjshr"] = m.shrout * m.cfacshr
    m["ISSUE_1Y"] = np.log(m.adjshr / lag_by_months(m, "adjshr", 11))
    m["ISSUE_5Y"] = np.log(m.adjshr / lag_by_months(m, "adjshr", 60))
    m["lr"] = np.log1p(m.ret)
    lr = sum(np.nan_to_num(lag_by_months(m, "lr", j)) for j in range(1, 12))
    cnt = sum(np.isfinite(lag_by_months(m, "lr", j)) for j in range(1, 12))
    m["RET_12_2"] = np.where(cnt >= 8, np.expm1(lr), np.nan)
    return m[["permno", "ym", "mi", "date", "PRC", "ME", "LN_ME", "LN_PRICE", "RET_1", "RET_12_2",
              "ISSUE_1Y", "ISSUE_5Y"]]


# ----------------------------------------------------------------------------- Compustat

def compustat(monthly):
    f = read("comp_funda")
    link = read("ccm_link")
    if f is None or link is None:
        print("  Compustat missing: CH, PM, PROFIT, TEF, ZS, LN_BM, CFV will be NaN")
        return monthly
    for col in ["seq", "ceq", "pstk", "pstkrv", "pstkl", "txditc", "at", "lt", "che", "ni", "ib",
                "dp", "revt", "sale", "oiadp", "ebit", "act", "lct", "re", "sstk", "prstkc", "dv",
                "dltis", "dltr", "dlcch"]:
        if col not in f:
            f[col] = np.nan
    ps = f.pstkrv.fillna(f.pstkl).fillna(f.pstk).fillna(0)
    se = f.seq.fillna(f.ceq + f.pstk.fillna(0)).fillna(f["at"] - f["lt"])
    f["BE"] = se + f.txditc.fillna(0) - ps
    f["EBIT"] = f.ebit.fillna(f.oiadp)
    f["SALE"] = f.revt.fillna(f.sale)
    f["CF"] = f.ni + f.dp.fillna(0)
    flows = f[["sstk", "prstkc", "dv", "dltis", "dltr", "dlcch"]].fillna(0)
    f["TEF_num"] = flows.sstk - flows.prstkc - flows.dv + flows.dltis - flows.dltr + flows.dlcch
    f = f.merge(link, on="gvkey")
    f = f[(f.datadate >= f.linkdt) & (f.datadate <= f.linkenddt.fillna(pd.Timestamp("2100-01-01")))]
    f["avail"] = (f.datadate + pd.offsets.MonthEnd(C.COMPUSTAT_LAG_MONTHS))
    f = f.sort_values(["avail", "datadate"]).drop_duplicates(["permno", "avail"], keep="last")
    keep = ["permno", "avail", "at", "che", "SALE", "EBIT", "ib", "BE", "TEF_num", "act", "lct",
            "re", "lt", "CF"]
    f = f[keep].dropna(subset=["permno"])
    f["permno"] = f.permno.astype(int)
    left = monthly.copy()
    left["me_date"] = left.ym.dt.to_timestamp(how="end").dt.normalize()
    left = left.sort_values("me_date")
    m = pd.merge_asof(left, f.sort_values("avail"), left_on="me_date", right_on="avail",
                      by="permno", direction="backward", tolerance=pd.Timedelta(days=550))
    pos_at = m["at"].where(m["at"] > 0)
    m["CH"] = m.che / pos_at
    m["PM"] = m.EBIT / m.SALE.where(m.SALE > 0)
    m["PROFIT"] = m.ib / m.BE.where(m.BE > 0)
    m["TEF"] = m.TEF_num / pos_at
    m["ZS"] = (1.2 * (m.act - m.lct) / pos_at + 1.4 * m.re / pos_at + 3.3 * m.EBIT / pos_at
               + 0.6 * m.ME / m["lt"].where(m["lt"] > 0) + m.SALE / pos_at)
    m["LN_BM"] = np.log(m.BE.where(m.BE > 0) / m.ME)
    # CFV: variance over the past 60 months (>= 24) of cash flow / market equity
    m = m.sort_values(["permno", "ym"])
    m["cf_me"] = m.CF / m.ME
    m["CFV"] = (m.groupby("permno").cf_me.rolling(60, min_periods=24).var()
                .reset_index(level=0, drop=True))
    return m.drop(columns=["me_date", "avail", "at", "che", "SALE", "EBIT", "ib", "BE", "TEF_num",
                           "act", "lct", "re", "lt", "CF", "cf_me"])


# ----------------------------------------------------------------------------- IBES

def ibes(monthly):
    s, link = read("ibes_statsum"), read("ibes_link")
    if s is None or link is None:
        print("  IBES missing: DISP will be NaN")
        monthly["DISP"] = np.nan
        return monthly
    s = s[(s.numest >= 2) & (s.meanest.abs() > 0)].copy()
    s["DISP"] = s.stdev / s.meanest.abs() * 100
    s = s.merge(link.dropna(subset=["permno"]), on="ticker")
    s = s[(s.statpers >= s.sdate) & (s.statpers <= s.edate.fillna(pd.Timestamp("2100-01-01")))]
    s = s.sort_values("score").drop_duplicates(["permno", "statpers"])
    s["permno"] = s.permno.astype(int)
    left = monthly.copy()
    left["me_date"] = left.ym.dt.to_timestamp(how="end").dt.normalize()
    m = pd.merge_asof(left.sort_values("me_date"), s[["permno", "statpers", "DISP"]].sort_values("statpers"),
                      left_on="me_date", right_on="statpers", by="permno", direction="backward",
                      tolerance=pd.Timedelta(days=95))
    return m.drop(columns=["me_date", "statpers"])
