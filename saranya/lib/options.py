"""Option sample construction (filters + attrition) and delta-hedged return engine."""

import numpy as np
import pandas as pd

import config as C
from lib import bs


# ----------------------------------------------------------------------------- loading

def numpy_dtypes(df):
    """WRDS returns pandas nullable dtypes (Float64, Int64, boolean) whose missing value is pd.NA,
    which breaks numpy comparisons. Convert to plain numpy dtypes (missing -> NaN)."""
    for col in df.columns:
        dt = df[col].dtype
        if isinstance(dt, pd.api.extensions.ExtensionDtype) and dt.kind in "iufb":
            if dt.kind in "iu" and not df[col].isna().any():
                df[col] = df[col].astype("int64")
            else:
                df[col] = df[col].astype("float64")
    return df


def read(name, columns=None):
    f = C.RAW / f"{name}.parquet"
    if not f.exists():
        return None
    df = numpy_dtypes(pd.read_parquet(f, columns=columns))
    for col in df.columns:
        if col in ("date", "exdate", "ex_date", "sdate", "edate", "namedt", "nameendt",
                   "last_date", "datadate", "linkdt", "linkenddt", "statpers"):
            df[col] = pd.to_datetime(df[col])
    return df


def years_available():
    return sorted(int(f.stem.split("_")[-1]) for f in C.RAW.glob("om_selected_*.parquet"))


class Static:
    """Data shared across years: calendar, rf, links, names, dividends."""

    def __init__(self):
        ff = read("ff_daily").sort_values("date").reset_index(drop=True)
        self.calendar = pd.DatetimeIndex(ff.date)
        self.rf_daily = pd.Series(ff.rf.values, index=self.calendar)
        me = ff.groupby(ff.date.dt.to_period("M")).date.max()
        self.month_ends = pd.DatetimeIndex(me.values)
        self.link = read("om_crsp_link")
        self.names = read("crsp_names")
        self.dist = read("om_distrd")
        if self.dist is not None:
            self.dist = self.dist[self.dist.amount > 0].sort_values("ex_date")


# ----------------------------------------------------------------------------- filters

class Attrition:
    def __init__(self, year):
        self.year, self.rows = year, []

    def __call__(self, step, df):
        calls = int((df.cp_flag == "C").sum())
        self.rows.append({"year": self.year, "step": step, "options": len(df), "calls": calls,
                          "stocks": df.secid.nunique()})
        return df


def link_permno(df, static):
    link = static.link.dropna(subset=["permno"])
    m = df.merge(link, on="secid", how="inner")
    m = m[(m.date >= m.sdate) & (m.date <= m.edate.fillna(pd.Timestamp("2100-01-01")))]
    m = m.sort_values("score").drop_duplicates(["secid", "date", "cp_flag"])
    m["permno"] = m.permno.astype(int)
    return m.drop(columns=["sdate", "edate", "score"])


def share_codes(df, static):
    n = static.names
    m = df.merge(n[["permno", "namedt", "nameendt", "shrcd"]], on="permno", how="left")
    m = m[(m.date >= m.namedt) & (m.date <= m.nameendt)]
    m = m.drop_duplicates(["secid", "date", "cp_flag"])
    return m[m.shrcd.isin(C.SHARE_CODES)].drop(columns=["namedt", "nameendt"])


def no_dividend_before_expiry(df, static):
    if static.dist is None or static.dist.empty:
        return df
    left = df.sort_values("date").reset_index()
    d = static.dist[["secid", "ex_date"]].rename(columns={"ex_date": "next_ex"})
    d = d.sort_values("next_ex")
    left = pd.merge_asof(left, d, left_on="date", right_on="next_ex", by="secid",
                         direction="forward", allow_exact_matches=False)
    bad = left.loc[left.next_ex.notna() & (left.next_ex <= left.exdate), "index"]
    return df.drop(index=bad)


def build_sample(year, static, crsp_prices):
    """Apply the papers' filters in order and log the attrition of each step."""
    att = Attrition(year)
    df = read(f"om_selected_{year}")
    df = df[df.date.isin(static.month_ends)].copy()
    df["strike"] = df.strike.astype(float)
    df["spot"] = df.spot.abs()
    df["mid"] = (df.best_bid + df.best_offer) / 2
    df["dte"] = (df.exdate - df.date).dt.days
    df["moneyness"] = df.spot / df.strike
    att("selected in SQL (shortest maturity > 30d, closest ATM)", df)

    df = att("linked to CRSP permno", link_permno(df, static))
    df = att("common stock (share code 10/11)", share_codes(df, static))
    df = df.merge(crsp_prices, on=["permno", "date"], how="left")
    df = att("no ex-dividend date before expiry", no_dividend_before_expiry(df, static))
    q = ((df.volume > 0) & (df.best_bid > 0) & (df.best_bid < df.best_offer) & (df.mid >= C.MIN_MID))
    df = att("volume>0, bid>0, bid<ask, mid>=1/8", df[q])
    r = df.date.map(static.rf_daily).fillna(0).values * 252
    T = df.dte.values / 365
    pvk = df.strike.values * np.exp(-r * T)
    call = df.cp_flag.values == "C"
    lo = np.where(call, np.maximum(0, df.spot - pvk), np.maximum(0, pvk - df.spot))
    hi = np.where(call, df.spot, pvk)
    df = att("no-arbitrage bounds", df[(df.mid.values >= lo) & (df.mid.values <= hi)])
    df = att("moneyness S/K in [0.8, 1.2]", df[df.moneyness.between(*C.MONEYNESS)])
    df = att("implied vol available", df[df.impl_volatility > 0])
    mode = df.groupby("date").exdate.agg(lambda s: s.mode().iloc[0])
    df = att("majority maturity of the month = CAO-HAN SAMPLE", df[df.exdate.values == df.date.map(mode).values])
    # Zhan et al. add two filters Cao-Han do not use: price >= $5 and a call AND a put on the stock.
    # Keep every row (Cao-Han sample) and flag the Zhan subset.
    df = df.copy()
    df["f_price5"] = (df.crsp_prc >= C.MIN_STOCK_PRICE).values
    att(f"  Zhan only: CRSP price >= ${C.MIN_STOCK_PRICE:.0f}", df[df.f_price5])
    paired = df[df.f_price5].groupby(["secid", "date"]).cp_flag.transform("nunique") == 2
    df["zhan_ok"] = False
    df.loc[paired.index[paired.values], "zhan_ok"] = True
    att("  Zhan only: both call and put = ZHAN SAMPLE", df[df.zhan_ok])
    return df.reset_index(drop=True), pd.DataFrame(att.rows)


def exit_filter(df, paper):
    """Each paper's own filters re-applied at the EXIT date (month-end t+1). Uses information not
    known at entry, so it is only for reproducing the published samples, never for the headline.
      cao-han: same-day exit quote, bid > 0, mid >= 1/8 (their exit volume rule can't be checked:
               the daily path pull has no volume)
      zhan:    the same plus exit S/K in [0.8, 1.2]"""
    ok = (df.exit_age_m == 0) & (df.exit_bid_m > 0) & (df.exit_mid_m >= C.MIN_MID)
    if paper == "zhan":
        ok &= df.exit_moneyness_m.between(*C.MONEYNESS)
    return ok.fillna(False).astype(bool)


# ----------------------------------------------------------------------------- returns

def returns(sample, year, static):
    """Delta-hedged returns for every option in `sample` (one month-end cohort-year).

    Outputs per option (decimals, per holding period):
      w_bh_m / w_bh_x     return to WRITING the delta-neutral option, buy-and-hold (Zhan et al.),
                          to next month-end / to expiry: (W1 - W0)/|W0|, W = Delta0*S - O
      cu_bh_m / cu_bh_x   quoted half-spreads paid (entry + exit) / |W0|; net = gross - k*cu
      l_dh_m / l_dh_x     LONG option, delta rebalanced daily, Cao-Han Eq. (1) gain / |Delta0 S0 - O0|
      w_dhc_m             writer, daily rebalanced, compounded H_{n+1}/H_n (Cao-Han Table 8), calls
      volvol_path         std/mean of the option's IV over the month (becomes VOLVOL next month)
    """
    if sample.empty:
        return sample
    cal = static.calendar
    pos = pd.Series(np.arange(len(cal)), index=cal)
    me_next = pd.Series(static.month_ends[1:], index=static.month_ends[:-1])
    s = sample.copy()
    s["e"] = s.date.map(pos)
    s["h1"] = s.date.map(me_next).map(pos)
    s["hm"] = np.searchsorted(cal.values, s.exdate.values, side="right") - 1
    s = s[s.e.notna()].copy()
    s["h1"] = s.h1.fillna(-1).astype(int)
    s["e"] = s.e.astype(int)
    s["K1"] = np.where(s.h1 > s.e, s.h1 - s.e, -1)
    s["Km"] = np.where((s.hm > s.e) & (s.exdate <= cal[-1]), s.hm - s.e, -1)
    s["L"] = np.maximum(s.K1, s.Km) + 1
    s = s[s.L > 1].reset_index(drop=True)
    n_opt = len(s)
    opt = np.repeat(np.arange(n_opt), s.L.values)
    k = np.arange(len(opt)) - np.repeat(np.cumsum(s.L.values) - s.L.values, s.L.values)
    ci = np.repeat(s.e.values, s.L.values) + k
    valid_ci = ci < len(cal)
    g = pd.DataFrame({"opt": opt, "k": k, "ci": np.minimum(ci, len(cal) - 1)})
    g["date"] = cal.values[g.ci]
    g.loc[~valid_ci, "date"] = pd.NaT
    g["optionid"] = s.optionid.values[opt]
    g["secid"] = s.secid.values[opt]

    paths = read(f"om_paths_{year}")
    paths = paths[paths.optionid.isin(s.optionid)].drop_duplicates(["optionid", "date"])
    g = g.merge(paths[["optionid", "date", "best_bid", "best_offer", "impl_volatility", "cfadj"]],
                on=["optionid", "date"], how="left")
    sec = pd.concat([x for x in (read(f"om_secprd_{year}"), read(f"om_secprd_{year + 1}")) if x is not None])
    sec = sec[sec.secid.isin(s.secid)].drop_duplicates(["secid", "date"])
    g = g.merge(sec.rename(columns={"cfadj": "cfadj_s"}), on=["secid", "date"], how="left")
    g = g.sort_values(["opt", "k"]).reset_index(drop=True)
    # entry row: the selection record is authoritative (same OptionMetrics row as the path)
    r0 = (g.k == 0).values
    for col in ["best_bid", "best_offer", "impl_volatility"]:
        g.loc[r0, col] = s[col].values[g.opt.values[r0]]

    ok_q = (g.best_offer > 0) & (g.best_bid >= 0) & (g.best_offer >= g.best_bid)
    g["mid"] = np.where(ok_q, (g.best_bid + g.best_offer) / 2, np.nan)
    g["half"] = np.where(ok_q, (g.best_offer - g.best_bid) / 2, np.nan)
    g["S"] = g.close.abs()
    g["last_q"] = np.where(g.mid.notna(), g.k, np.nan)
    for col in ["last_q", "mid", "half", "S", "impl_volatility", "cfadj", "cfadj_s"]:
        g[col] = g.groupby("opt", sort=False)[col].ffill()
    g["age"] = g.k - g.last_q
    grp = g.groupby("opt", sort=False)

    # per-option constants broadcast to rows
    K = s.strike.values[opt]
    is_call = s.cp_flag.values[opt] == "C"
    T = (s.exdate.values[opt] - g.date.values) / np.timedelta64(1, "D") / 365.0
    r = g.date.map(static.rf_daily).fillna(0).values * 252
    g["delta"] = bs.delta(g.S.values, K, np.maximum(T, 0), r, g.impl_volatility.values, is_call)
    intrinsic = np.where(is_call, np.maximum(g.S - K, 0), np.maximum(K - g.S, 0))

    K1 = s.K1.values[opt]
    Km = s.Km.values[opt]
    # option value used on each row: market mid, except intrinsic on the expiry row
    O_month = g.mid.values
    O_mat = np.where(g.k.values == Km, intrinsic, g.mid.values)

    # adjustments (splits etc.) anywhere in the window -> drop the window
    first = g.groupby("opt").first()
    adj = (g.cfadj.values != first.cfadj.values[opt]) | (g.cfadj_s.values != first.cfadj_s.values[opt])
    adj_m = np.bincount(opt, weights=(adj & (g.k.values <= K1)), minlength=n_opt) > 0
    adj_x = np.bincount(opt, weights=(adj & (g.k.values <= Km)), minlength=n_opt) > 0

    S = g.S.values
    dlt = g.delta.values
    S_next = grp.S.shift(-1).values
    dates = g.date.values
    a_days = (grp.date.shift(-1).values - dates) / np.timedelta64(1, "D")

    def eq1(O, last):
        """Cao-Han Eq. (1): long option gain with daily delta hedge and financing."""
        O_next = pd.Series(O).groupby(opt).shift(-1).values
        m = g.k.values < last
        hedge = np.where(m, dlt * (S_next - S), 0.0)
        fin = np.where(m, a_days * r / 365.0 * (O - dlt * S), 0.0)
        bad = np.bincount(opt, weights=m & ~np.isfinite(hedge + fin), minlength=n_opt) > 0
        H = np.bincount(opt, weights=np.nan_to_num(hedge), minlength=n_opt)
        F = np.bincount(opt, weights=np.nan_to_num(fin), minlength=n_opt)
        # compounded writer return (calls): prod (Delta_n S_{n+1} - O_{n+1}) / (Delta_n S_n - O_n)
        ratio = (dlt * S_next - O_next) / (dlt * S - O)
        lr = np.where(m, np.log(np.where(ratio > 0, ratio, np.nan)), 0.0)
        badc = np.bincount(opt, weights=m & ~np.isfinite(lr), minlength=n_opt) > 0
        LR = np.bincount(opt, weights=np.nan_to_num(lr), minlength=n_opt)
        return H, F, bad, np.where(badc, np.nan, np.expm1(LR))

    row0 = g.k.values == 0
    O0 = g.mid.values[row0]
    S0 = S[row0]
    D0 = dlt[row0]
    hs0 = g.half.values[row0]
    W0 = np.abs(D0 * S0 - O0)

    def at(values, krow):
        """Value on the row where k == krow for each option (nan if krow < 0)."""
        out = np.full(n_opt, np.nan)
        hit = g.k.values == krow
        out[opt[hit]] = values[hit]
        return out

    res = s[["secid", "date", "optionid", "cp_flag"]].copy()
    # ---- month horizon
    O1, S1, age1, hs1 = at(O_month, K1), at(S, K1), at(g.age.values, K1), at(g.half.values, K1)
    stale = age1 > C.EXIT_STALE_DAYS
    H, F, bad, comp = eq1(O_month, K1)
    gain = O1 - O0 - H - F
    keep = (s.K1.values > 0) & ~stale & ~adj_m & ~bad
    res["exit_age_m"] = age1
    # exit-day state, used only to TEST whether the papers' samples condition on the exit
    # (e.g. requiring a valid quote or moneyness in [0.8, 1.2] at month-end t+1). Never a filter here.
    res["exit_moneyness_m"] = S1 / s.strike.values
    res["exit_bid_m"] = at(g.best_bid.values, K1)
    res["exit_mid_m"] = O1
    res["w_bh_m"] = np.where(keep, ((D0 * S1 - O1) - (D0 * S0 - O0)) / W0, np.nan)
    res["cu_bh_m"] = np.where(keep, (hs0 + hs1) / W0, np.nan)
    res["l_dh_m"] = np.where(keep, gain / W0, np.nan)
    res["w_dhc_m"] = np.where(keep & (s.cp_flag.values == "C"), comp, np.nan)
    # stock trading cost of the hedge, per |W0|: buy-and-hold trades Delta0 at entry and exit;
    # daily hedging also trades |Delta_n - Delta_{n-1}| every day
    res["sc_bh_m"] = np.where(keep, C.STOCK_COST * np.abs(D0) * (S0 + S1) / W0, np.nan)
    prev = pd.Series(dlt).groupby(opt).shift(1).fillna(0).values
    in_m = g.k.values < K1
    traded = np.where(in_m, np.abs(dlt - prev) * S, 0.0)
    last_hold = at(dlt, K1 - 1)
    sc_dh = C.STOCK_COST * (np.bincount(opt, weights=np.nan_to_num(traded), minlength=n_opt)
                            + np.abs(last_hold) * S1)
    res["sc_dh_m"] = np.where(keep, sc_dh / W0, np.nan)
    # ---- maturity horizon
    Ox, Sx = at(O_mat, Km), at(S, Km)
    Hx, Fx, badx, _ = eq1(O_mat, Km)
    keepx = (s.Km.values > 0) & ~adj_x & ~badx & np.isfinite(Sx)
    res["w_bh_x"] = np.where(keepx, ((D0 * Sx - Ox) - (D0 * S0 - O0)) / W0, np.nan)
    res["cu_bh_x"] = np.where(keepx, hs0 / W0, np.nan)
    res["sc_bh_x"] = np.where(keepx, C.STOCK_COST * np.abs(D0) * (S0 + Sx) / W0, np.nan)
    res["l_dh_x"] = np.where(keepx, (Ox - O0 - Hx - Fx) / W0, np.nan)
    res["adj_dropped"] = adj_m | adj_x
    # ---- IV dispersion over the month (known at the next month-end)
    in_m = g.k.values <= K1
    iv = np.where(in_m, g.impl_volatility.values, np.nan)
    ivs = pd.DataFrame({"opt": opt, "iv": iv}).groupby("opt").iv.agg(["std", "mean", "count"])
    res["volvol_path"] = np.where(ivs["count"].values >= 12, ivs["std"].values / ivs["mean"].values, np.nan)
    res["bs_delta0"] = D0
    out = s.drop(columns=["e", "h1", "hm", "K1", "Km", "L"]).merge(
        res, on=["secid", "date", "optionid", "cp_flag"], how="left")
    return out
