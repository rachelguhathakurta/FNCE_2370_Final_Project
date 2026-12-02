"""STEP 4: test the pre-registered hypotheses (docs/RESEARCH_DESIGN.md section 3).

Every table goes to output_<tag>/tables/*.csv; headline numbers go to output_<tag>/results.json,
which step5 turns into verdicts. Run step3 first; this script refuses to run if step3 failed.

Return conventions (decimals per month, indexed by ENTRY month-end t, realized over t -> t+1):
  w_bh_m   writer, buy-and-hold (Zhan)          l_dh_m  long, daily-hedged Eq.1 (Cao-Han)
  w_dhc_m  writer, daily-hedged, compounded     *_x     same, held to expiry
"""

import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge

import config as C
from lib import factors as F
from lib import options as O
from lib import stats as S

warnings.filterwarnings("ignore", category=RuntimeWarning)
RESULTS = {}
ALL_CHARS = list(C.ZHAN_CHARS) + C.CONTROL_CHARS + C.EXPLAIN_CHARS + C.OPTION_CHARS


def save(df, name):
    df.to_csv(C.TABLES / f"{name}.csv")
    return df


def window(df, start, end):
    return df[(df.date >= pd.Timestamp(start)) & (df.date <= pd.Timestamp(end))]


def holding_month(dates):
    return pd.PeriodIndex(pd.DatetimeIndex(dates), freq="M") + 1


def row(series, **extra):
    r = S.nw_mean(series)
    return {**extra, "mean": r["mean"], "t": r["t"], "p": r["p"], "T": r["T"],
            "sharpe_ann": S.sharpe(series)}


# ----------------------------------------------------------------------------- Table 1

def summary(calls):
    a = calls[["w_bh_m", "w_bh_x", "l_dh_m", "l_dh_x", "w_dhc_m", "moneyness", "dte", "vega_s",
               "spread_rel"]].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).T
    save(a, "T1A_option_returns_pooled")
    stats = []
    for c in ALL_CHARS:
        g = calls.groupby("date")[c]
        cs = pd.DataFrame({"mean": g.mean(), "sd": g.std(), "p10": g.quantile(0.1), "p50": g.median(),
                           "p90": g.quantile(0.9)}).mean()
        stats.append({"char": c, "obs": int(calls[c].notna().sum()), **cs.to_dict()})
    save(pd.DataFrame(stats).set_index("char"), "T1B_characteristics_ts_avg_of_cs")
    corr = calls.groupby("date")[ALL_CHARS].corr(method="pearson").groupby(level=1).mean()
    save(corr.loc[ALL_CHARS, ALL_CHARS], "T2_avg_cross_sectional_correlations")


# ----------------------------------------------------------------------------- H1

def h1(ch_df, zh_df):
    rows = []
    for cp in ("C", "P"):
        ch_cp, zh_cp = ch_df[ch_df.cp_flag == cp], zh_df[zh_df.cp_flag == cp]
        for col, (start, end, label) in {
            "l_dh_m": (C.CH_START, C.CH_END, "Cao-Han window"),
            "l_dh_x": (C.CH_START, C.CH_END, "Cao-Han window"),
            "w_bh_m": (C.ZHAN_START, C.ZHAN_END, "Zhan window"),
            "w_bh_x": (C.ZHAN_START, C.ZHAN_END, "Zhan window"),
        }.items():
            d = ch_cp if col.startswith("l_") else zh_cp   # each paper's own sample
            for wlabel, w in ((label, window(d, start, end)), ("full sample", d)):
                cs = w.groupby("date")[col].mean()
                rows.append({"cp": cp, "return": col, "window": wlabel, "pooled_mean": w[col].mean(),
                             "pooled_sd": w[col].std(), "pooled_median": w[col].median(),
                             "n": int(w[col].notna().sum()), **row(cs)})
    t = save(pd.DataFrame(rows), "H1_average_delta_hedged_returns")
    pick = lambda c, r, wl: t[(t.cp == c) & (t["return"] == r) & (t.window == wl)].iloc[0].to_dict()
    RESULTS["H1"] = {
        "ch_call_month": pick("C", "l_dh_m", "Cao-Han window"),
        "ch_call_maturity": pick("C", "l_dh_x", "Cao-Han window"),
        "zhan_call_month": pick("C", "w_bh_m", "Zhan window"),
        "zhan_call_maturity": pick("C", "w_bh_x", "Zhan window"),
        "ch_put_month": pick("P", "l_dh_m", "Cao-Han window"),
    }


# ----------------------------------------------------------------------------- H2

def h2(calls):
    d = window(calls, C.CH_START, C.CH_END)
    out, rows = {}, []
    for ret, label in (("w_dh_m", "Eq.1 gain / |W0| (headline)"), ("w_dhc_m_w", "compounded H, winsorized")):
        for scheme in ("EW", "VW", "OVW"):
            R, sp = S.sort_spread(d, "IVOL", ret=ret, n=5, scheme=scheme)
            r = {"return": label, "scheme": scheme, **{f"Q{int(k)}": R[k].mean() for k in R.columns}, **row(sp)}
            rows.append(r)
            out[scheme if ret == "w_dh_m" else f"{scheme}_compounded"] = r
    save(pd.DataFrame(rows).set_index(["return", "scheme"]), "H2a_ivol_quintiles_short_daily_hedged_calls")
    d = S.winsorize(d, ["IVOL", "RV1", "LN_ME", "LN_BM", "RET_1", "RET_12_2", "VOL_DEV"])
    d["SYSVOL"] = np.sqrt(np.maximum(d.RV1 ** 2 - d.IVOL ** 2, 0))
    models = {"IVOL": ["IVOL"], "IVOL+SYSVOL": ["IVOL", "SYSVOL"],
              "IVOL+controls": ["IVOL", "SYSVOL", "VOL_DEV", "LN_ME", "LN_BM", "RET_1", "RET_12_2"]}
    fm = []
    for name, xs in models.items():
        res, _ = S.fama_macbeth(d, "l_dh_x", xs)
        for x in xs:
            fm.append({"model": name, "var": x, "coef": res.loc[x, "mean"], "t": res.loc[x, "t"]})
    fm = save(pd.DataFrame(fm), "H2b_fama_macbeth_long_dh_to_maturity")
    ivol_fm = fm[(fm.model == "IVOL+SYSVOL") & (fm["var"] == "IVOL")].iloc[0].to_dict()
    RESULTS["H2"] = {"sort": out, "fm_ivol": ivol_fm}


# ----------------------------------------------------------------------------- H3

def zhan_spreads(d, ret="w_bh_m", n=10, scheme="VW", k_cost=0.0, chars=None, cost_mode="both_legs"):
    out = {}
    for ch, sign in (chars or C.ZHAN_CHARS).items():
        _, sp = S.sort_spread(d, ch, ret=ret, cost=ret.replace("w_", "cu_"), n=n, scheme=scheme,
                              sign=sign, k_cost=k_cost, cost_mode=cost_mode)
        out[ch] = sp
    return out


def h3(calls, puts):
    d = window(calls, C.ZHAN_START, C.ZHAN_END)
    tab = []
    deciles = {}
    for scheme in ("VW", "EW", "OVW"):
        for ch, sign in C.ZHAN_CHARS.items():
            R, sp10 = S.sort_spread(d, ch, n=10, scheme=scheme, sign=sign)
            _, sp5 = S.sort_spread(d, ch, n=5, scheme=scheme, sign=sign)
            r10, r5 = S.nw_mean(sp10), S.nw_mean(sp5)
            tab.append({"char": ch, "scheme": scheme, "spread_10_1": r10["mean"], "t_10_1": r10["t"],
                        "p_10_1": r10["p"], "spread_5_1": r5["mean"], "t_5_1": r5["t"],
                        "sharpe_ann": S.sharpe(sp10), "months": r10["T"]})
            if scheme == "VW":
                deciles[ch] = R.mean()
    tab = pd.DataFrame(tab)
    for scheme in ("VW", "EW", "OVW"):
        m = tab.scheme == scheme
        tab.loc[m, "fdr_pass"] = S.bh_fdr(tab.loc[m, "p_10_1"].values)
    vw = tab[tab.scheme == "VW"].set_index("char")
    vw["paper_spread"] = [C.ZHAN_TABLE3_VW[c][0] for c in vw.index]
    vw["paper_t"] = [C.ZHAN_TABLE3_VW[c][1] for c in vw.index]
    vw["paper_se"] = vw.paper_spread / vw.paper_t
    vw["in_paper_ci"] = (vw.spread_10_1 - vw.paper_spread).abs() <= 1.96 * vw.paper_se
    save(tab, "H3a_zhan_decile_spreads_all_weights")
    save(vw, "H3b_vw_spreads_vs_paper")
    save(pd.DataFrame(deciles).T, "H3c_vw_decile_returns")

    # Table 4 analog: subperiods (holding-month classification)
    sp = zhan_spreads(d)
    ff = F.monthly_factors()
    sub = []
    for ch, s in sp.items():
        hm = holding_month(s.index)
        mid = s.index[len(s) // 2] if len(s) else None
        mkt = ff.reindex(hm).mktrf.values
        rec = F.recession(hm)
        cuts = {"first half": s.index <= mid, "second half": s.index > mid,
                "January": hm.month == 1, "Feb-Dec": hm.month != 1,
                "market up": mkt > 0, "market down": mkt <= 0,
                "NBER expansion": ~rec, "NBER recession": rec}
        for name, mask in cuts.items():
            sub.append({"char": ch, "subsample": name, **row(s[np.asarray(mask)])})
    save(pd.DataFrame(sub).pivot(index="char", columns="subsample", values="mean"), "H3d_subperiod_means")
    save(pd.DataFrame(sub).pivot(index="char", columns="subsample", values="t"), "H3d_subperiod_t")

    # Table 5 analog: dependent double sorts on known determinants
    controls = ["IVOL", "LN_AMIHUD", "VOL_DEV", "SPREAD_REL", "LN_ME", "LN_BM", "RET_1", "RET_12_2", "VEGA_S"]
    ds = {}
    for ch, sign in C.ZHAN_CHARS.items():
        ds[ch] = {ctl: S.nw_mean(S.double_sort(d, ctl, ch, sign=sign))["t"] for ctl in controls}
        ds[ch].update({f"{ctl}_mean": S.nw_mean(S.double_sort(d, ctl, ch, sign=sign))["mean"]
                       for ctl in ("IVOL", "LN_AMIHUD")})
    save(pd.DataFrame(ds).T, "H3e_double_sort_t_stats")

    # Table 6 analog: transaction costs
    costs = {}
    for k in C.COST_FRACTIONS:
        costs[f"{int(k * 100)}% of quoted"] = {ch: S.nw_mean(s)["mean"] for ch, s in zhan_spreads(d, k_cost=k).items()}
    costs_t = {f"t {int(k * 100)}%": {ch: S.nw_mean(s)["t"] for ch, s in zhan_spreads(d, k_cost=k).items()}
               for k in C.COST_FRACTIONS}
    paper_style = {f"net-of-legs {int(k * 100)}%": {ch: S.nw_mean(s)["mean"] for ch, s in
                                                    zhan_spreads(d, k_cost=k, cost_mode="net_of_legs").items()}
                   for k in (0.5, 1.0)}
    cost_tab = save(pd.DataFrame(costs).join(pd.DataFrame(costs_t)).join(pd.DataFrame(paper_style)),
                    "H3f_spreads_after_costs")

    # robustness: puts and to-maturity
    rob = {}
    dp = window(puts, C.ZHAN_START, C.ZHAN_END)
    for ch, s in zhan_spreads(dp).items():
        rob.setdefault(ch, {})["puts_month"] = S.nw_mean(s)["mean"]
        rob[ch]["puts_month_t"] = S.nw_mean(s)["t"]
    for ch, s in zhan_spreads(d, ret="w_bh_x").items():
        rob[ch]["calls_maturity"] = S.nw_mean(s)["mean"]
        rob[ch]["calls_maturity_t"] = S.nw_mean(s)["t"]
    # daily-hedged writer returns (Zhan's Table A2 robustness): removes the month-long unhedged drift
    dh = {}
    for ch, sp in zhan_spreads(d, ret="w_dh_m").items():
        r = S.nw_mean(sp)
        rob[ch]["calls_daily_hedged"], rob[ch]["calls_daily_hedged_t"] = r["mean"], r["t"]
        dh[ch] = {"mean": r["mean"], "t": r["t"], "p": r["p"]}
    save(pd.DataFrame(rob).T, "H3g_robustness_puts_maturity_daily_hedged")

    # Mechanism of the exit-date selection (implementable sample only): which deciles lose options
    # when each paper's filters are re-applied at exit, and how did the dropped options do?
    mech = {}
    if C.SAMPLE_MODE == "implementable":
        x = d.dropna(subset=["w_bh_m"]).copy()
        x["kept"] = O.exit_filter(x, "zhan").values
        for ch, sign in C.ZHAN_CHARS.items():
            y = x.dropna(subset=[ch]).copy()
            y["_b"] = S.bins(y.assign(_s=sign * y[ch]), "_s", 10)
            y = y.dropna(subset=["_b"])
            g = y.groupby("_b")
            row_ = {"kept_share_D1": g.kept.mean().get(1.0), "kept_share_D10": g.kept.mean().get(10.0),
                    "dropped_mean_D1": y[~y.kept & (y._b == 1)].w_bh_m.mean(),
                    "dropped_mean_D10": y[~y.kept & (y._b == 10)].w_bh_m.mean(),
                    "kept_mean_D1": y[y.kept & (y._b == 1)].w_bh_m.mean(),
                    "kept_mean_D10": y[y.kept & (y._b == 10)].w_bh_m.mean()}
            # EW 10-1 spread on all options vs only the options that survive the exit filter
            row_["spread_ew_all"] = S.nw_mean(S.sort_spread(y, ch, n=10, scheme="EW", sign=sign)[1])["mean"]
            row_["spread_ew_kept"] = S.nw_mean(S.sort_spread(y[y.kept], ch, n=10, scheme="EW", sign=sign)[1])["mean"]
            mech[ch] = row_
        save(pd.DataFrame(mech).T, "H3h_exit_selection_mechanism")

    RESULTS["H3"] = {
        "vw": vw[["spread_10_1", "t_10_1", "p_10_1", "fdr_pass", "paper_spread", "paper_t", "in_paper_ci"]]
        .reset_index().to_dict(orient="records"),
        "n_fdr_right_sign": int(((vw.fdr_pass == True) & (vw.spread_10_1 > 0)).sum()),
        "n_t3": int((vw.t_10_1 >= C.T_HURDLE).sum()),
        "avg_spread_vw": float(vw.spread_10_1.mean()),
        "avg_spread_net_base": float(np.mean(list(costs[f"{int(C.BASE_COST * 100)}% of quoted"].values()))),
        "avg_spread_net_100": float(cost_tab["100% of quoted"].mean()),
        "avg_spread_net_of_legs_100": float(cost_tab["net-of-legs 100%"].mean()),
        "n_positive_net_base": int(sum(S.nw_mean(s)["t"] >= 1.96 for s in
                                       zhan_spreads(d, k_cost=C.BASE_COST).values())),
        "double_sort_min_t": float(pd.DataFrame(ds).T[controls].min().min()),
        "daily_hedged": dh,
        "n_daily_hedged_sig": int(sum(v["t"] >= 1.96 for v in dh.values())),
        "mechanism": mech,
    }


def h4b(calls):
    """Zhan Section 3: how much do VRP, MAX5, VOLVOL shrink the Fama-MacBeth slopes?"""
    d = window(calls, C.ZHAN_START, C.ZHAN_END)
    cols = list(C.ZHAN_CHARS) + C.EXPLAIN_CHARS
    d = S.winsorize(d, cols)
    rows = []
    for ch in C.ZHAN_CHARS:
        sets = {"VRP": ["VRP"], "MAX5": ["MAX5"], "VOLVOL": ["VOLVOL"], "all three": C.EXPLAIN_CHARS}
        for name, ctl in sets.items():
            sub = d.dropna(subset=[ch] + ctl)
            base, _ = S.fama_macbeth(sub, "w_bh_m", [ch])
            full, _ = S.fama_macbeth(sub, "w_bh_m", [ch] + ctl)
            b0, b1 = base.loc[ch, "mean"], full.loc[ch, "mean"]
            rows.append({"char": ch, "control": name, "coef_no_control": b0, "t_no_control": base.loc[ch, "t"],
                         "coef_with_control": b1, "t_with_control": full.loc[ch, "t"],
                         "shrink": 1 - b1 / b0 if b0 else np.nan,
                         **{f"coef_{c}": full.loc[c, "mean"] for c in ctl},
                         **{f"t_{c}": full.loc[c, "t"] for c in ctl}})
    t = save(pd.DataFrame(rows), "H4b_explanations_fama_macbeth")
    # shrink is only meaningful for characteristics that predict to begin with
    base_sig = t[t.t_no_control.abs() >= 1.96]
    RESULTS["H4b"] = base_sig.groupby("control").agg(
        avg_shrink=("shrink", "mean"), n_chars=("char", "count"),
        still_sig=("t_with_control", lambda x: int((x.abs() >= 1.96).sum()))).to_dict(orient="index")


# ----------------------------------------------------------------------------- H4

def h4(calls):
    d = window(calls, C.ZHAN_START, C.ZHAN_END)
    strat = pd.DataFrame(zhan_spreads(d))
    _, fivol = S.sort_spread(calls, "IVOL")
    _, filliq = S.sort_spread(calls, "LN_AMIHUD")
    ff = F.monthly_factors()
    strat.index = holding_month(strat.index)
    opt = pd.DataFrame({"F_IVOL": fivol, "F_ILLIQ": filliq})
    opt.index = holding_month(opt.index)
    stock_f = [c for c in ["mktrf", "smb", "hml", "rmw", "cma", "umd"] if c in ff and ff[c].notna().any()]
    X = ff[stock_f].join(opt, how="outer")
    models = {"raw": [], "FF5+UMD": stock_f, "2 option factors": ["F_IVOL", "F_ILLIQ"],
              "FF5+UMD+2 option": stock_f + ["F_IVOL", "F_ILLIQ"]}
    rows = []
    for ch in strat:
        for name, fs in models.items():
            y = strat[ch].dropna()
            if not fs:
                r = S.nw_mean(y)
                rows.append({"char": ch, "model": name, "alpha": r["mean"], "t": r["t"], "r2": np.nan})
                continue
            res, n, r2 = S.nw_ols(y, X.reindex(y.index)[fs])
            rows.append({"char": ch, "model": name, "alpha": res.loc["const", "coef"],
                         "t": res.loc["const", "t"], "r2": r2})
    t = pd.DataFrame(rows)
    save(t.pivot(index="char", columns="model", values="alpha"), "H4a_alphas")
    save(t.pivot(index="char", columns="model", values="t"), "H4a_alpha_t")
    summ = t.groupby("model").agg(avg_abs_alpha=("alpha", lambda x: x.abs().mean()),
                                  n_sig=("t", lambda x: int((x.abs() >= 1.96).sum())))
    save(summ, "H4c_alpha_summary")
    RESULTS["H4"] = {"summary": summ.to_dict(orient="index"), "stock_factors_used": stock_f}


# ----------------------------------------------------------------------------- H5

def decay_test(s, sample_end, public):
    s = s.dropna()
    if s.empty:
        return {}
    post_s = (s.index > pd.Timestamp(sample_end)).astype(float)
    post_p = (s.index > pd.Timestamp(public)).astype(float)
    X = pd.DataFrame({"post_sample": post_s, "post_pub": post_p}, index=s.index)
    X = X.loc[:, X.sum() >= 6]          # need >= 6 months in a regime to estimate it
    if X.empty:
        return {"in_sample_mean": s.mean(), "months_post_sample": int(post_s.sum()), "note": "no post-sample data"}
    res, n, _ = S.nw_ols(s, X)
    out = {"in_sample_mean": res.loc["const", "coef"], "in_sample_t": res.loc["const", "t"],
           "months_post_sample": int(post_s.sum()), "months_post_pub": int(post_p.sum())}
    for c in X:
        out[f"{c}_coef"] = res.loc[c, "coef"]
        out[f"{c}_t"] = res.loc[c, "t"]
        out[f"{c}_mde"] = 2.8 * res.loc[c, "se"]
    if "post_sample_coef" in out:
        out["decline_pct_post_sample"] = -out["post_sample_coef"] / out["in_sample_mean"]
        out["post_sample_mean"] = s[post_s == 1].mean()
    return out


def h5(calls, ch_calls):
    rows = []
    sp = zhan_spreads(calls)
    for ch, s in sp.items():
        rows.append({"strategy": f"Zhan {ch} 10-1 VW", **decay_test(s, C.ZHAN_END, C.ZHAN_PUBLIC)})
    avg = pd.DataFrame(sp).mean(axis=1)
    rows.append({"strategy": "Zhan average of 10", **decay_test(avg, C.ZHAN_END, C.ZHAN_PUBLIC)})
    series = pd.DataFrame(sp).assign(zhan_avg=avg)
    for scheme in ("EW", "VW"):
        _, s = S.sort_spread(ch_calls, "IVOL", ret="w_dh_m", n=5, scheme=scheme)
        series[f"ch_ivol_{scheme}"] = s
        rows.append({"strategy": f"Cao-Han IVOL 5-1 {scheme}", **decay_test(s, C.CH_END, C.CH_PUBLIC)})
    save(series, "series_strategy_spreads")
    t = save(pd.DataFrame(rows).set_index("strategy"), "H5_post_publication_decay")
    z = t.loc[[f"Zhan {c} 10-1 VW" for c in C.ZHAN_CHARS]]
    RESULTS["H5"] = {
        "table": t.reset_index().replace({np.nan: None}).to_dict(orient="records"),
        "n_negative_post_sample": int((z.get("post_sample_coef", pd.Series(dtype=float)) < 0).sum()),
        "avg_row": t.loc["Zhan average of 10"].replace({np.nan: None}).to_dict(),
        "ch_ew_row": t.loc["Cao-Han IVOL 5-1 EW"].replace({np.nan: None}).to_dict(),
    }


# ----------------------------------------------------------------------------- H6

def rank_features(df, cols):
    X = df.groupby("date")[cols].rank(pct=True) - 0.5
    return X.fillna(0.0)


def select(make, grid, Xtr, ytr, Xva, yva):
    """Pick the parameter dict in `grid` with the lowest validation MSE (validation = last training months)."""
    best, best_mse = None, np.inf
    for params in grid:
        m = make(**params)
        m.fit(Xtr, ytr)
        mse = np.mean((yva - m.predict(Xva)) ** 2)
        if mse < best_mse:
            best, best_mse = params, mse
    return best


ENET_GRID = [{"alpha": a, "l1_ratio": r} for a in C.LASSO_ALPHAS for r in C.ENET_L1_RATIOS]
MAKE = {
    "ols": lambda **k: LinearRegression(),
    "ridge": lambda **k: Ridge(**k),
    "lasso": lambda **k: Lasso(max_iter=2000, **k),
    "enet": lambda **k: ElasticNet(max_iter=2000, **k),
    "gbrt": lambda **k: HistGradientBoostingRegressor(**C.GBRT_FIXED, **k),
}


def evaluate(o, sig):
    """Out-of-sample style scorecard for one prediction column on panel `o`."""
    ic = S.spearman_by_date(o, sig, "y")
    _, gross = S.sort_spread(o, sig, n=10, scheme="VW")
    _, net = S.sort_spread(o, sig, n=10, scheme="VW", k_cost=C.BASE_COST)
    g, n_ = S.nw_mean(gross), S.nw_mean(net)
    return ic, gross, net, {"ic_mean": ic.mean(), "ic_t": S.nw_mean(ic)["t"], "gross_spread": g["mean"],
                            "gross_t": g["t"], "gross_sharpe": S.sharpe(gross), "net_spread": n_["mean"],
                            "net_t": n_["t"], "net_sharpe": S.sharpe(net), "months": g["T"]}


def h6(calls):
    feats = ALL_CHARS
    d = calls.dropna(subset=["w_bh_m"]).copy().reset_index(drop=True)
    X = rank_features(d, feats)
    d["y"] = d.w_bh_m - d.groupby("date").w_bh_m.transform("mean")
    d["composite"] = sum(sign * X[c] for c, sign in C.ZHAN_CHARS.items()) / len(C.ZHAN_CHARS)
    for c, sign in C.ZHAN_CHARS.items():
        d[f"sig_{c}"] = sign * X[c]
    d["sig_IVOL"] = X["IVOL"]
    years = sorted(d.date.dt.year.unique())
    first = max(C.ML_FIRST_OOS_YEAR, years[0] + 5)
    preds = {m: pd.Series(np.nan, index=d.index) for m in MAKE}
    chosen = []
    for y in [y for y in years if y >= first]:
        cutoff = pd.Timestamp(f"{y - 1}-11-30")           # entries realized by Dec 31 of y-1
        tr = d.date <= cutoff
        te = d.date.dt.year == y
        if te.sum() == 0 or tr.sum() < 1000:
            continue
        months = np.sort(d.loc[tr, "date"].unique())
        vstart = months[-C.ML_VALID_MONTHS] if len(months) > C.ML_VALID_MONTHS + 24 else months[len(months) // 2]
        fit, val = tr & (d.date < vstart), tr & (d.date >= vstart)
        args = (X[fit], d.y[fit], X[val], d.y[val])
        params = {"ols": {},
                  "ridge": select(MAKE["ridge"], [{"alpha": a} for a in C.RIDGE_ALPHAS], *args),
                  "lasso": select(MAKE["lasso"], [{"alpha": a} for a in C.LASSO_ALPHAS], *args),
                  "enet": select(MAKE["enet"], ENET_GRID, *args),
                  "gbrt": select(MAKE["gbrt"], C.GBRT_GRID, *args)}
        models = {name: MAKE[name](**params[name]) for name in MAKE}
        for name, m in models.items():
            m.fit(X[tr], d.y[tr])
            preds[name][te] = m.predict(X[te])
        nz = int((models["lasso"].coef_ != 0).sum())
        nz_e = int((models["enet"].coef_ != 0).sum())
        chosen.append({"year": y, "ridge_alpha": params["ridge"]["alpha"], "lasso_alpha": params["lasso"]["alpha"],
                       "lasso_nonzero": nz, "enet_alpha": params["enet"]["alpha"],
                       "enet_l1_ratio": params["enet"]["l1_ratio"], "enet_nonzero": nz_e,
                       "gbrt_leaves": params["gbrt"]["max_leaf_nodes"], "gbrt_lr": params["gbrt"]["learning_rate"],
                       "train_rows": int(tr.sum())})
        last_params = params
        print(f"  H6 {y}: ridge alpha {params['ridge']['alpha']:g}, lasso alpha {params['lasso']['alpha']:g} "
              f"({nz} nonzero), enet {params['enet']['alpha']:g}/{params['enet']['l1_ratio']} ({nz_e} nonzero), "
              f"gbrt {params['gbrt']['max_leaf_nodes']} leaves", flush=True)
    save(pd.DataFrame(chosen).set_index("year"), "H6a_penalty_choices")
    for name, p in preds.items():
        d[f"pred_{name}"] = p
    oos = d[d.date.dt.year >= first].copy()
    signals = [f"pred_{m}" for m in MAKE] + ["composite"] + [f"sig_{c}" for c in C.ZHAN_CHARS] + ["sig_IVOL"]
    rows, series = [], {}
    for sig in signals:
        o = oos.dropna(subset=[sig])
        ic, gross, net, score = evaluate(o, sig)
        r2 = 1 - ((o.y - o[sig]) ** 2).sum() / (o.y ** 2).sum() if sig.startswith("pred_") else np.nan
        top = o.assign(b=S.bins(o, sig, 10))
        top = top[top.b == 10].groupby("date").permno.apply(set)
        turn = np.mean([1 - len(a & b) / max(len(b), 1) for a, b in zip(top.values[:-1], top.values[1:])])
        series[f"{sig}_gross"], series[f"{sig}_net"] = gross, net
        rows.append({"signal": sig, **score, "oos_r2_cs": r2, "max_drawdown_net": S.max_drawdown(net),
                     "top_decile_turnover": turn})
    t = save(pd.DataFrame(rows).set_index("signal"), "H6b_oos_signal_combination")
    save(pd.DataFrame(series), "series_h6_oos")
    singles = t.loc[[f"sig_{c}" for c in C.ZHAN_CHARS]]

    # In-sample vs out-of-sample (exploratory, added after first results): refit each model ONCE on all months
    # with the hyperparameters chosen in the last walk-forward year, score it on the same OOS months.
    # Same months, same portfolio rule; the only difference is whether the model saw those months.
    iso = []
    oos_mask = d.date.dt.year >= first
    for name in MAKE:
        if not chosen:
            break
        m = MAKE[name](**last_params[name])
        m.fit(X, d.y)
        col = f"is_{name}"
        d[col] = m.predict(X)
        _, _, _, s_is = evaluate(d[oos_mask].dropna(subset=[col]), col)
        s_oos = t.loc[f"pred_{name}"]
        iso.append({"model": name, **{f"in_{k}": v for k, v in s_is.items() if k != "months"},
                    **{f"out_{k}": s_oos[k] for k in ("ic_mean", "ic_t", "gross_spread", "gross_t", "gross_sharpe",
                                                      "net_spread", "net_t", "net_sharpe")}})
    iso = save(pd.DataFrame(iso).set_index("model"), "H6c_in_vs_out_of_sample") if iso else pd.DataFrame()
    post = oos[oos.date > pd.Timestamp(C.ZHAN_END)]
    comp_post = S.nw_mean(S.sort_spread(post, "composite", n=10, scheme="VW", k_cost=C.BASE_COST)[1]) \
        if post.date.nunique() >= 12 else {"mean": np.nan, "t": np.nan, "T": 0}
    RESULTS["H6"] = {"table": t.reset_index().to_dict(orient="records"),
                     "median_single_gross_sharpe": float(singles.gross_sharpe.median()),
                     "median_single_net_sharpe": float(singles.net_sharpe.median()),
                     "composite_post_zhan_net": comp_post, "first_oos_year": int(first),
                     "in_vs_out": iso.reset_index().to_dict(orient="records") if len(iso) else []}
    d[["secid", "permno", "date", "cp_flag", "pred_ridge", "composite"]].to_parquet(C.WORK / "h6_predictions.parquet")
    return d


# ----------------------------------------------------------------------------- H7

def h7(calls, h6d):
    d = calls.merge(h6d[["secid", "date", "pred_ridge", "composite"]], on=["secid", "date"], how="left")
    rows, out = [], {}
    for sig, ret in (("IVOL", "w_dh_m"), ("IVOL", "w_bh_m"), ("pred_ridge", "w_bh_m"), ("composite", "w_bh_m")):
        x = d.dropna(subset=[sig, ret, "LN_ME"]).copy()
        x["size_t"] = S.bins(x, "LN_ME", 3)
        per = {}
        for tcode, label in ((1.0, "small"), (2.0, "mid"), (3.0, "large")):
            sub = x[x.size_t == tcode]
            sub = sub.assign(_b=np.ceil(sub.groupby("date")[sig].rank(pct=True, method="first") * 5))
            p = S.port(sub, "_b", [ret], "EW")[ret]
            per[label] = (p[5.0] - p[1.0]).dropna() if 5.0 in p and 1.0 in p else pd.Series(dtype=float)
        diff = (per["small"] - per["large"]).dropna()
        top = x[x.groupby("date").ME.rank(ascending=False) <= 50]
        top = top.assign(_b=np.ceil(top.groupby("date")[sig].rank(pct=True, method="first") * 5))
        pt = S.port(top, "_b", [ret], "EW")[ret]
        mega = (pt[5.0] - pt[1.0]).dropna() if 5.0 in pt else pd.Series(dtype=float)
        r = {"signal": sig, "return": ret}
        for label, s in {**per, "small-large": diff, "top 50 by size": mega}.items():
            m = S.nw_mean(s)
            r[f"{label}"], r[f"{label} t"] = m["mean"], m["t"]
        rows.append(r)
        out[f"{sig}|{ret}"] = r
    save(pd.DataFrame(rows), "H7_size_terciles")
    RESULTS["H7"] = out


def main():
    status = C.CHECKS_FILE
    if not status.exists() or (pd.read_csv(status).status == "FAIL").any():
        sys.exit("step3 has not passed. Run step3_procedure_checks.py and fix failures first.")
    df = pd.read_parquet(C.WORK / "analysis_panel.parquet")
    # Writer, daily-hedged. Headline = minus Cao-Han Eq.1 gain / |Delta0 S0 - O0| (well behaved).
    # Table 8's compounded H_{n+1}/H_n explodes when H nears zero (deep OTM calls), so it is
    # reported only after winsorizing at 0.5/99.5% each month (deviation log, design doc s.8).
    df["w_dh_m"] = -df.l_dh_m
    df["cu_dh_m"] = df.cu_bh_m
    df["w_dhc_m_w"] = S.winsorize(df[["date", "w_dhc_m"]], ["w_dhc_m"]).w_dhc_m
    df["cu_dhc_m_w"] = df.cu_bh_m
    df["sc_dhc_m_w"] = df.sc_dh_m
    # Cao-Han sample = all rows; Zhan sample = rows flagged zhan_ok (price >= $5, call AND put)
    ch_df, zh_df = df, df[df.zhan_ok]
    if C.SAMPLE_MODE == "paper":   # reproduce the published samples (uses exit-date information)
        ch_df = df[O.exit_filter(df, "cao-han")]
        zh_df = zh_df[O.exit_filter(zh_df, "zhan")]
    print(f"Sample mode: {C.SAMPLE_MODE}")
    ch_calls = ch_df[ch_df.cp_flag == "C"].copy()
    calls = zh_df[zh_df.cp_flag == "C"].copy()
    puts = zh_df[zh_df.cp_flag == "P"].copy()
    print("Table 1/2 summary"); summary(calls)
    print("H1"); h1(ch_df, zh_df)
    print("H2"); h2(ch_calls)
    print("H3"); h3(calls, puts)
    print("H4"); h4(calls)
    print("H4b"); h4b(calls)
    print("H5"); h5(calls, ch_calls)
    print("H6"); h6d = h6(calls)
    print("H7"); h7(ch_calls, h6d)
    RESULTS["meta"] = {"synthetic": C.SYNTHETIC, "sample_mode": C.SAMPLE_MODE, "first_month": str(df.date.min().date()),
                       "last_month": str(df.date.max().date()), "call_months": int(len(calls)),
                       "call_months_cao_han_sample": int(len(ch_calls))}
    (C.OUT / "results.json").write_text(json.dumps(RESULTS, indent=2, default=lambda o: None if
                                                    (isinstance(o, float) and np.isnan(o)) else
                                                    (o.item() if hasattr(o, "item") else str(o))))
    print("done; tables in", C.TABLES)


if __name__ == "__main__":
    main()
