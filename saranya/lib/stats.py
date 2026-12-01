"""Inference and portfolio tools: Newey-West, Fama-MacBeth, sorts, FDR."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as st

import config as C


def nw_lags(T):
    return C.NW_LAGS if C.NW_LAGS is not None else int(np.floor(4 * (T / 100) ** (2 / 9)))


def nw_mean(x):
    """Mean of a time series with a Newey-West standard error."""
    x = pd.Series(x).dropna()
    T = len(x)
    if T < 6:
        return {"mean": x.mean() if T else np.nan, "se": np.nan, "t": np.nan, "p": np.nan, "T": T}
    r = sm.OLS(x.values, np.ones(T)).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags(T)})
    return {"mean": r.params[0], "se": r.bse[0], "t": r.tvalues[0], "p": r.pvalues[0], "T": T}


def nw_ols(y, X, add_const=True):
    d = pd.concat([pd.Series(y, name="y"), pd.DataFrame(X)], axis=1).dropna()
    Xm = sm.add_constant(d.drop(columns="y")) if add_const else d.drop(columns="y")
    r = sm.OLS(d.y, Xm).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags(len(d))})
    return pd.DataFrame({"coef": r.params, "se": r.bse, "t": r.tvalues, "p": r.pvalues}), len(d), r.rsquared


def winsorize(df, cols, by="date", q=C.WINSOR):
    out = df.copy()
    g = out.groupby(by)
    for c in cols:
        lo, hi = g[c].transform(lambda s: s.quantile(q[0])), g[c].transform(lambda s: s.quantile(q[1]))
        out[c] = out[c].clip(lo, hi)
    return out


def bins(df, col, n, by="date"):
    """1..n bins of `col` within each `by` group (NaN if group too thin or value missing)."""
    pct = df.groupby(by)[col].rank(pct=True, method="first")
    count = df.groupby(by)[col].transform("count")
    b = np.ceil(pct * n)
    return b.where(count >= max(n * 5, C.MIN_STOCKS_PER_MONTH))


def weights(df, scheme):
    if scheme == "EW":
        return pd.Series(1.0, index=df.index)
    if scheme == "VW":
        return df.ME
    if scheme == "OVW":
        return df.oi_value
    raise ValueError(scheme)


def port(df, bin_col, value_cols, scheme="VW"):
    """Weighted mean of value_cols per (date, bin). Returns {value_col: date x bin frame}."""
    w = weights(df, scheme)
    d = df[[bin_col, "date"] + value_cols].assign(_w=w).dropna(subset=[bin_col, "_w"])
    d = d[d._w > 0]
    out = {}
    for v in value_cols:
        x = d.dropna(subset=[v])
        num = (x[v] * x._w).groupby([x.date, x[bin_col]]).sum()
        den = x._w.groupby([x.date, x[bin_col]]).sum()
        out[v] = (num / den).unstack()
    return out


def sort_spread(df, signal, ret="w_bh_m", cost="cu_bh_m", n=10, scheme="VW", sign=+1, k_cost=0.0,
                cost_mode="both_legs"):
    """Monthly portfolio returns by bins of sign*signal; spread = top - bottom (writer view).

    Net of costs (k = effective/quoted spread):
      both_legs (correct for a long-short): the top leg writes and pays k*cu, the bottom leg BUYS
                 and also pays k*cu -> spread_net = top - bottom - k*(cu_top + cu_bottom).
      net_of_legs: difference of two writer-net returns -> top - bottom - k*(cu_top - cu_bottom).
                 Costs largely cancel; we report it because Zhan Table 6 magnitudes look like this.
    """
    d = df.dropna(subset=[signal, ret]).copy()
    d["_s"] = sign * d[signal]
    d["_b"] = bins(d, "_s", n)
    stock = ret.replace("w_", "sc_")
    cols = [ret, cost] + ([stock] if stock in d else [])
    p = port(d, "_b", cols, scheme)
    R, CU = p[ret], p[cost]
    spread = R.get(float(n)) - R.get(1.0)
    if k_cost:
        sgn = 1.0 if cost_mode == "both_legs" else -1.0
        spread = spread - k_cost * (CU.get(float(n)) + sgn * CU.get(1.0))
        if stock in p:   # hedge trading cost (config.STOCK_COST), paid by both legs
            spread = spread - (p[stock].get(float(n)) + sgn * p[stock].get(1.0))
    return R, spread.dropna()


def double_sort(df, control, signal, ret="w_bh_m", n=5, scheme="VW", sign=+1):
    """Dependent sort: control quintiles, then signal quintiles within each; average across
    control groups. Returns the monthly (n - 1) spread series."""
    d = df.dropna(subset=[control, signal, ret]).copy()
    d["_c"] = bins(d, control, n)
    d["_s"] = sign * d[signal]
    d["_b"] = np.ceil(d.groupby(["date", "_c"])["_s"].rank(pct=True, method="first") * n)
    d = d.dropna(subset=["_c"])
    w = weights(d, scheme)
    d = d.assign(_w=w)[w > 0]
    num = (d[ret] * d._w).groupby([d.date, d._c, d._b]).sum()
    den = d._w.groupby([d.date, d._c, d._b]).sum()
    cell = (num / den).unstack("_b")
    agg = cell.groupby(level="date").mean()
    return (agg[float(n)] - agg[1.0]).dropna()


def fama_macbeth(df, y, xs, min_obs=30):
    rows = []
    for date, g in df.dropna(subset=[y] + xs).groupby("date"):
        if len(g) < max(min_obs, len(xs) + 10):
            continue
        X = np.column_stack([np.ones(len(g))] + [g[x].values for x in xs])
        b, *_ = np.linalg.lstsq(X, g[y].values, rcond=None)
        rows.append([date] + list(b))
    coefs = pd.DataFrame(rows, columns=["date", "const"] + xs).set_index("date")
    res = pd.DataFrame({c: nw_mean(coefs[c]) for c in coefs}).T
    return res, coefs


def bh_fdr(p, q=C.FDR_Q):
    """Benjamini-Hochberg: boolean array of discoveries."""
    p = np.asarray(p, dtype=float)
    m = np.isfinite(p).sum()
    order = np.argsort(np.where(np.isfinite(p), p, np.inf))
    passed = np.zeros(len(p), dtype=bool)
    thresh = q * np.arange(1, len(p) + 1) / max(m, 1)
    ok = np.where(p[order] <= thresh)[0]
    if len(ok):
        passed[order[: ok.max() + 1]] = True
    return passed & np.isfinite(p)


def sharpe(x, periods=12):
    x = pd.Series(x).dropna()
    return np.sqrt(periods) * x.mean() / x.std() if len(x) > 2 and x.std() > 0 else np.nan


def spearman_by_date(df, a, b):
    out = {}
    for date, g in df.dropna(subset=[a, b]).groupby("date"):
        if len(g) >= 20:
            out[date] = st.spearmanr(g[a], g[b]).statistic
    return pd.Series(out)


def max_drawdown(x):
    w = (1 + pd.Series(x).fillna(0)).cumprod()
    return (w / w.cummax() - 1).min()
