"""STEP 6: slide-ready figures comparing the tradable (headline) sample, the as-published
sample and the papers. Run after steps 4-5 have run in both sample modes (run_all does this).

Output: output_<tag>/deck_figures/NN_name.png (16:9, 150 dpi) plus all_figures.pdf to browse.
Colors mean the same thing on every chart:
  blue = tradable sample (ours, headline)   orange = as-published sample (ours)   gray = paper
"""

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

import config as C
from lib import options as O

warnings.filterwarnings("ignore")

TRADE, PUB, PAPER = "#257de0", "#f47230", "#9a9a9a"
AQUA, DARK = "#00b894", "#4d4d4d"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LABEL = {"t": "Tradable (ours)", "a": "As-published (ours)", "p": "Paper"}
plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 21, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": INK, "axes.labelcolor": INK, "axes.edgecolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "legend.frameon": False, "legend.fontsize": 14, "figure.dpi": 100,
})

T_DIR = C.ROOT / f"output_{C.TAG}" / "tables"
A_DIR = C.ROOT / f"output_{C.TAG}_as_published" / "tables"
OUT = C.ROOT / f"output_{C.TAG}" / "deck_figures"
OUT.mkdir(parents=True, exist_ok=True)
CHARS = list(C.ZHAN_CHARS)
NICE = {"CFV": "Cash-flow\nvariance", "CH": "Cash\nholdings", "DISP": "Analyst\ndispersion",
        "ISSUE_1Y": "Issuance\n1y", "ISSUE_5Y": "Issuance\n5y", "TEF": "External\nfinancing",
        "PM": "Profit\nmargin (-)", "LN_PRICE": "Stock\nprice (-)", "PROFIT": "Profit-\nability (-)",
        "ZS": "Z-score\n(-)"}
PAPER_PCT = {   # Table 1 rows: mean, p10, p25, median, p75, p90 (decimals)
    "zhan": dict(mean=0.0350, p10=-0.0145, p25=0.0128, median=0.0332, p75=0.0584, p90=0.0912),
    "ch": dict(mean=-0.0081, p10=-0.0547, p25=-0.0286, median=-0.0092, p75=0.0090, p90=0.0376),
}
FIGS = []


# ----------------------------------------------------------------------------- helpers

def tab(d, name, **kw):
    f = d / f"{name}.csv"
    return pd.read_csv(f, **kw) if f.exists() else None


def new(title, subtitle=None, ncols=1, nrows=1, sharey=False):
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.33, 7.5), sharey=sharey, squeeze=False)
    fig.suptitle(title, x=0.012, y=0.975, ha="left", va="top", fontsize=22, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.012, 0.905, subtitle, ha="left", va="top", fontsize=14, color=INK2)
    for ax in axes.flat:
        style(ax)
    return fig, axes


def style(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def pct_axis(ax, axis="y", decimals=1):
    def f(v, _):
        x = round(100 * v, 6)
        return f"{x:.{decimals}f}%" if abs(x - round(x, decimals)) < 1e-9 else f"{x:g}%"
    fmt = matplotlib.ticker.FuncFormatter(f)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def zero(ax, axis="y"):
    (ax.axhline if axis == "y" else ax.axvline)(0, color=INK2, linewidth=1.2)


def save(fig, name, note=None):
    if note:
        fig.text(0.012, 0.015, note, ha="left", fontsize=11, color=INK2)
    fig.tight_layout(rect=(0, 0.04 if note else 0.01, 1, 0.86))
    path = OUT / f"{len(FIGS) + 1:02d}_{name}.png"
    fig.savefig(path, dpi=150, facecolor="white")
    FIGS.append(fig)
    print("  wrote", path.name)


def bar_labels(ax, bars, values, fmt="{:.2f}%", scale=100, size=12):
    for b, v in zip(bars, values):
        if np.isfinite(v):
            ax.annotate(fmt.format(scale * v), (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 4 if v >= 0 else -16), textcoords="offset points", ha="center",
                        fontsize=size, color=INK)


def top_legend(ax, ncol=4):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=ncol, borderaxespad=0.3)


def grouped(ax, groups, series, width=0.8, errors=None, labels=False, fmt="{:.2f}%", scale=100):
    """series: list of (label, color, values). errors: optional list of half-widths per series."""
    n = len(series)
    x = np.arange(len(groups))
    w = width / n
    for i, (lab, col, vals) in enumerate(series):
        err = None if errors is None or errors[i] is None else errors[i]
        bars = ax.bar(x - width / 2 + w * (i + 0.5), vals, w * 0.92, color=col, label=lab,
                      yerr=err, error_kw=dict(ecolor=INK2, elinewidth=1, capsize=0))
        if labels:
            bar_labels(ax, bars, vals, fmt=fmt, scale=scale, size=10)
    ax.set_xticks(x, groups)
    return x


# ----------------------------------------------------------------------------- panel-based figures

def panel_figs(df):
    calls = df[df.cp_flag == "C"]
    zh = calls[calls.zhan_ok & calls.date.between(C.ZHAN_START, C.ZHAN_END)]
    ch = calls[calls.date.between(C.CH_START, C.CH_END)]
    zh_a, ch_a = zh[O.exit_filter(zh, "zhan")], ch[O.exit_filter(ch, "cao-han")]

    # headline averages
    fig, ax = new("Average delta-hedged return: tradable vs as-published vs paper",
                  "Mean monthly return in each paper's own sample window")
    ax = ax[0, 0]
    grouped(ax, ["Cao-Han: long call,\ndaily hedge (1996-2009)", "Zhan: call writer,\nbuy-and-hold (1996-2016)"],
            [(LABEL["t"], TRADE, [ch.l_dh_m.mean(), zh.w_bh_m.mean()]),
             (LABEL["a"], PUB, [ch_a.l_dh_m.mean(), zh_a.w_bh_m.mean()]),
             (LABEL["p"], PAPER, [PAPER_PCT["ch"]["mean"], PAPER_PCT["zhan"]["mean"]])], width=0.7, labels=True)
    zero(ax)
    pct_axis(ax)
    top_legend(ax)
    save(fig, "headline_means")

    for key, (t, a, col, title, sub) in {
        "zhan": (zh, zh_a, "w_bh_m", "Zhan: distribution of monthly writer returns",
                 "Return to writing a delta-hedged call for one month (Zhan et al.), 1996-2016"),
        "ch": (ch, ch_a, "l_dh_m", "Cao-Han: distribution of monthly long-call returns",
               "Return to a daily delta-hedged long call for one month (Cao-Han), 1996-2009"),
    }.items():
        fig, ax = new(title, sub)
        ax = ax[0, 0]
        bins = np.linspace(-0.3, 0.25, 111)
        for d, c, lab in ((t, TRADE, LABEL["t"]), (a, PUB, LABEL["a"])):
            x = d[col].dropna().clip(-0.3, 0.25)
            mu = d[col].mean()   # pooled over option-months, unclipped: the papers' Table 1 definition, same as fig 02
            ax.hist(x, bins=bins, density=True, histtype="step", linewidth=2.5, color=c,
                    label=f"{lab}: mean {100 * mu:.2f}%")
            ax.axvline(mu, color=c, linewidth=1.5, linestyle="--")
        ax.axvline(PAPER_PCT[key]["mean"], color=PAPER, linewidth=3, label=f"Paper mean {100 * PAPER_PCT[key]['mean']:.2f}%")
        pct_axis(ax, "x", 0)
        ax.set_xlabel("monthly return")
        ax.set_yticks([])
        ax.legend(loc="upper left")
        save(fig, f"return_distribution_{key}", "Means pooled over all option-months, unclipped (the papers' Table 1 definition). Tails piled up at -30% / +25% for display only.")

    # percentile ladder vs paper
    fig, axes = new("Return percentiles: our two samples vs the papers",
                    "Pooled percentiles of option-month returns: tradable sample, as-published sample, paper", ncols=2)
    for ax, (key, t, a, col, name) in zip(axes[0], (("zhan", zh, zh_a, "w_bh_m", "Zhan: call writer, buy-and-hold"),
                                                     ("ch", ch, ch_a, "l_dh_m", "Cao-Han: long call, daily hedge"))):
        qs = ["p10", "p25", "median", "p75", "p90"]
        q = [0.1, 0.25, 0.5, 0.75, 0.9]
        x = np.arange(len(qs))
        for d, c, lab, off in ((t, TRADE, LABEL["t"], -0.18), (a, PUB, LABEL["a"], 0)):
            ax.scatter(x + off, d[col].quantile(q).values, s=130, color=c, label=lab, zorder=3)
        ax.scatter(x + 0.18, [PAPER_PCT[key][k] for k in qs], s=130, color=PAPER, marker="D", label=LABEL["p"], zorder=3)
        ax.set_xticks(x, ["10th", "25th", "median", "75th", "90th"])
        ax.set_title(name, fontsize=16)
        pct_axis(ax, "y", 0)
        zero(ax)
    axes[0, 0].legend(loc="upper left")
    save(fig, "percentiles_vs_paper")

    # yearly averages
    fig, ax = new("Writer return by year: tradable vs as-published",
                  "Average monthly return to writing delta-hedged calls (Zhan sample), by year")
    ax = ax[0, 0]
    zall = calls[calls.zhan_ok]
    za = zall[O.exit_filter(zall, "zhan")]
    for d, c, lab in ((zall, TRADE, LABEL["t"]), (za, PUB, LABEL["a"])):
        y = d.groupby(d.date.dt.year).w_bh_m.mean()
        ax.plot(y.index, y.values, color=c, linewidth=2.5, marker="o", markersize=8, label=lab)
    zero(ax)
    pct_axis(ax, "y", 1)
    years = zall.date.dt.year
    for yr in (2000, 2008, 2020):
        if years.min() <= yr <= years.max():
            ax.axvspan(yr - 0.4, yr + 0.4, color=GRID, zorder=0)
    top_legend(ax)
    save(fig, "yearly_writer_return", "Shaded: 2000 (dot-com), 2008 (financial crisis), 2020 (COVID).")

    # implied vs realized
    nxt = calls[["secid", "mi", "RV1"]].rename(columns={"RV1": "RV_next"}).copy()
    nxt["mi"] = nxt.mi - 1
    v = calls.merge(nxt, on=["secid", "mi"], how="left").dropna(subset=["impl_volatility", "RV_next"])
    m = v.groupby("date")[["impl_volatility", "RV_next"]].median()
    fig, ax = new("Implied vs subsequently realized volatility",
                  "Median across stocks: implied vol at entry vs volatility realized over the next month")
    ax = ax[0, 0]
    ax.plot(m.index, m.impl_volatility, color=TRADE, linewidth=2, label="Implied at entry")
    ax.plot(m.index, m.RV_next, color=DARK, linewidth=2, label="Realized next month")
    ax.fill_between(m.index, m.impl_volatility, m.RV_next, where=m.impl_volatility >= m.RV_next,
                    color=TRADE, alpha=0.28, label="Implied > realized (sellers earn)")
    ax.fill_between(m.index, m.impl_volatility, m.RV_next, where=m.impl_volatility < m.RV_next,
                    color=PUB, alpha=0.45, label="Realized > implied (sellers lose)")
    pct_axis(ax, "y", 0)
    top_legend(ax, ncol=2)
    save(fig, "implied_vs_realized_vol")

    # premium by price and size (tradable, Cao-Han sample)
    c2 = ch.assign(price_bucket=pd.cut(ch.crsp_prc, [0, 5, 10, 20, 50, np.inf],
                                       labels=["<$5", "$5-10", "$10-20", "$20-50", ">$50"]),
                   size_q=ch.groupby("date").LN_ME.transform(
                       lambda s: pd.qcut(s, 5, labels=False, duplicates="drop") + 1))
    fig, axes = new("Hedged long-call return by stock price and size",
                    "Average monthly return to a daily delta-hedged long call (Cao-Han sample, tradable)", ncols=2, sharey=True)
    for ax, (col, xl) in zip(axes[0], (("price_bucket", "stock price"), ("size_q", "size quintile (1 = smallest)"))):
        g = c2.groupby(col, observed=True).l_dh_m.mean()
        bars = ax.bar([str(i) for i in g.index], g.values, color=TRADE, width=0.6)
        bar_labels(ax, bars, g.values)
        zero(ax)
        pct_axis(ax, "y", 1)
        ax.set_xlabel(xl)
    save(fig, "premium_by_price_and_size")


# ----------------------------------------------------------------------------- table-based figures

def h3_figs():
    t, a = tab(T_DIR, "H3b_vw_spreads_vs_paper", index_col=0), tab(A_DIR, "H3b_vw_spreads_vs_paper", index_col=0)
    if t is None:
        return
    groups = [NICE[c] for c in CHARS]
    fig, ax = new("Zhan characteristic spreads: tradable, as-published, paper",
                  "10-1 spread, writing delta-hedged calls, value-weighted, % per month (bars: 95% CI)")
    ax = ax[0, 0]
    series, errs = [], []
    for d, c, lab in ((t, TRADE, LABEL["t"]), (a, PUB, LABEL["a"])):
        if d is not None:
            d = d.loc[CHARS]
            series.append((lab, c, d.spread_10_1.values))
            errs.append(1.96 * (d.spread_10_1 / d.t_10_1).abs().values)
    series.append((LABEL["p"], PAPER, t.loc[CHARS].paper_spread.values))
    errs.append(1.96 * (t.loc[CHARS].paper_spread / t.loc[CHARS].paper_t).abs().values)
    grouped(ax, groups, series, errors=errs)
    ax.tick_params(axis="x", labelsize=12)
    zero(ax)
    pct_axis(ax)
    top_legend(ax)
    save(fig, "zhan_spreads_three_way", "Characteristics marked (-) are sorted on the negative, as in the paper.")

    # decile profiles small multiples
    td, ad = tab(T_DIR, "H3c_vw_decile_returns", index_col=0), tab(A_DIR, "H3c_vw_decile_returns", index_col=0)
    fig, axes = new("Decile returns for each characteristic",
                    "Value-weighted return to writing delta-hedged calls, decile 1 to 10", ncols=5, nrows=2, sharey=True)
    for ax, ch in zip(axes.flat, CHARS):
        for d, c in ((td, TRADE), (ad, PUB)):
            if d is not None and ch in d.index:
                ax.plot(range(1, 11), d.loc[ch].values, color=c, linewidth=2.2, marker="o", markersize=4)
        ax.set_title(NICE[ch].replace("\n", " "), fontsize=13)
        ax.set_xticks([1, 10])
        zero(ax)
        pct_axis(ax, "y", 0)
    axes[0, 0].plot([], [], color=TRADE, label=LABEL["t"])
    axes[0, 0].plot([], [], color=PUB, label=LABEL["a"])
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    save(fig, "decile_profiles", " ")

    # mechanism
    m = tab(T_DIR, "H3h_exit_selection_mechanism", index_col=0)
    if m is not None:
        m = m.loc[CHARS]
        fig, axes = new("Which options survive to the exit date",
                        "Options dropped when Zhan's filters are re-applied at exit (tradable sample, 1996-2016)", ncols=2)
        ax = axes[0, 0]
        y = np.arange(len(CHARS))
        ax.hlines(y, m.kept_share_D1, m.kept_share_D10, color=GRID, linewidth=4)
        ax.scatter(m.kept_share_D1, y, s=120, color=DARK, label="Decile 1 (short leg)", zorder=3)
        ax.scatter(m.kept_share_D10, y, s=120, color=PUB, label="Decile 10 (long leg)", zorder=3)
        ax.set_yticks(y, [NICE[c].replace("\n", " ") for c in CHARS], fontsize=12)
        ax.invert_yaxis()
        pct_axis(ax, "x", 0)
        ax.set_title("Share of options that survive to exit", fontsize=15)
        style(ax, "x")
        ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.07), ncol=2, fontsize=12)
        ax = axes[0, 1]
        grouped(ax, ["Decile 1", "Decile 10"],
                [("Survivors", AQUA, [m.kept_mean_D1.mean(), m.kept_mean_D10.mean()]),
                 ("Dropped", PUB, [m.dropped_mean_D1.mean(), m.dropped_mean_D10.mean()])], labels=True)
        zero(ax)
        pct_axis(ax, "y", 0)
        ax.set_title("Mean writer return, avg of 10 chars", fontsize=15, pad=34)
        top_legend(ax)
        save(fig, "exit_selection_mechanism")

        fig, ax = new("10-1 spread: all options vs survivors only",
                      "Equal-weighted 10-1 spread on all options vs on options that survive to exit")
        ax = ax[0, 0]
        grouped(ax, [NICE[c] for c in CHARS], [("All options (tradable)", TRADE, m.spread_ew_all.values),
                                                ("Survivors only", PUB, m.spread_ew_kept.values)])
        ax.tick_params(axis="x", labelsize=12)
        zero(ax)
        pct_axis(ax)
        top_legend(ax)
        save(fig, "spread_all_vs_survivors")

    # daily-hedged robustness
    g = tab(T_DIR, "H3g_robustness_puts_maturity_daily_hedged", index_col=0)
    if g is not None and "calls_daily_hedged" in g:
        g = g.loc[CHARS]
        fig, ax = new("Buy-and-hold vs daily-hedged spreads (tradable)",
                      "Tradable sample, 10-1 spread (VW): buy-and-hold vs daily-hedged writer returns (95% CI)")
        ax = ax[0, 0]
        grouped(ax, groups, [("Buy-and-hold (Zhan)", TRADE, t.loc[CHARS].spread_10_1.values),
                             ("Daily-hedged", AQUA, g.calls_daily_hedged.values)],
                errors=[1.96 * (t.loc[CHARS].spread_10_1 / t.loc[CHARS].t_10_1).abs().values,
                        1.96 * (g.calls_daily_hedged / g.calls_daily_hedged_t).abs().values])
        ax.tick_params(axis="x", labelsize=12)
        zero(ax)
        pct_axis(ax)
        top_legend(ax)
        save(fig, "daily_vs_buyhold_spreads")

    # costs
    ct, ca = tab(T_DIR, "H3f_spreads_after_costs", index_col=0), tab(A_DIR, "H3f_spreads_after_costs", index_col=0)
    fig, ax = new("Zhan spreads after trading costs",
                  "Average of the 10 Zhan strategies, both legs paying the spread, % per month")
    ax = ax[0, 0]
    ks = [int(k * 100) for k in C.COST_FRACTIONS]
    for d, c, lab in ((ct, TRADE, LABEL["t"]), (ca, PUB, LABEL["a"])):
        if d is not None:
            ax.plot(ks, [d[f"{k}% of quoted"].mean() for k in ks], color=c, linewidth=2.5, marker="o",
                    markersize=10, label=lab)
    zero(ax)
    pct_axis(ax)
    ax.set_xlabel("effective spread as % of quoted spread (Zhan measure about 55%)")
    ax.legend(loc="upper right")
    save(fig, "costs_curve")


def h2_h7_figs():
    t, a = tab(T_DIR, "H2a_ivol_quintiles_short_daily_hedged_calls"), tab(A_DIR, "H2a_ivol_quintiles_short_daily_hedged_calls")
    if t is not None:
        fig, ax = new("Returns by IVOL quintile (Cao-Han)",
                      "Return to writing daily delta-hedged calls by IVOL quintile, EW, % per month, Cao-Han window 1996-2009")
        ax = ax[0, 0]
        pick = lambda d: d[(d.scheme == "EW") & d["return"].str.startswith("Eq.1")].iloc[0][["Q1", "Q2", "Q3", "Q4", "Q5"]].values.astype(float)
        series = [(LABEL["t"], TRADE, pick(t))] + ([(LABEL["a"], PUB, pick(a))] if a is not None else [])
        grouped(ax, ["Q1\nlow IVOL", "Q2", "Q3", "Q4", "Q5\nhigh IVOL"], series, labels=True)
        zero(ax)
        pct_axis(ax)
        top_legend(ax)
        save(fig, "ivol_quintiles", "Paper: Q5-Q1 about 1.4% equal-weighted.")

    t, a = tab(T_DIR, "H7_size_terciles"), tab(A_DIR, "H7_size_terciles")
    if t is not None:
        cols = ["small", "mid", "large", "top 50 by size"]
        r = lambda d: d[(d.signal == "IVOL") & (d["return"] == "w_dh_m")].iloc[0]
        fig, ax = new("IVOL spread by size tercile",
                      "IVOL quintile 5-1, daily-hedged call writers, EW, by size tercile, full sample 1996-2024")
        ax = ax[0, 0]
        series = [(LABEL["t"], TRADE, r(t)[cols].values.astype(float))]
        errs = [1.96 * np.abs(r(t)[cols].values.astype(float) / r(t)[[f"{c} t" for c in cols]].values.astype(float))]
        if a is not None:
            series.append((LABEL["a"], PUB, r(a)[cols].values.astype(float)))
            errs.append(1.96 * np.abs(r(a)[cols].values.astype(float) / r(a)[[f"{c} t" for c in cols]].values.astype(float)))
        grouped(ax, ["Small", "Mid", "Large", "50 largest"], series, errors=errs)
        zero(ax)
        pct_axis(ax)
        top_legend(ax)
        save(fig, "ivol_by_size", "Our first model traded 10 mega-caps: the last group.")


def time_series_figs():
    t, a = tab(T_DIR, "series_strategy_spreads", index_col=0, parse_dates=True), \
        tab(A_DIR, "series_strategy_spreads", index_col=0, parse_dates=True)
    if t is None:
        return
    for col, title, sub, events in (
        ("ch_ivol_EW", "Cao-Han IVOL strategy: cumulative return", "IVOL quintile 5-1, daily-hedged call writers, EW",
         ((C.CH_END, "sample ends"), (C.CH_PUBLIC, "on SSRN"))),
        ("zhan_avg", "Zhan strategies (average of 10): cumulative return", "10-1 spreads, buy-and-hold call writers, VW",
         ((C.ZHAN_END, "sample ends"), (C.ZHAN_PUBLIC, "published"))),
    ):
        fig, ax = new(title, sub)
        ax = ax[0, 0]
        for d, c, lab in ((t, TRADE, LABEL["t"]), (a, PUB, LABEL["a"])):
            if d is not None and col in d:
                s = d[col].fillna(0).cumsum()
                ax.plot(s.index, s.values, color=c, linewidth=2.5, label=lab)
        for k, (date, lab) in enumerate(events):
            if pd.Timestamp(date) <= t.index.max():
                ax.axvline(pd.Timestamp(date), color=INK2, linestyle="--", linewidth=1.2)
                ax.text(pd.Timestamp(date), 1.0 - 0.06 * k, f" {lab}", transform=ax.get_xaxis_transform(), va="top",
                        color=INK2, fontsize=12)
        zero(ax)
        pct_axis(ax, "y", 0)
        ax.set_ylabel("cumulative sum of monthly returns")
        ax.legend(loc="upper left", bbox_to_anchor=(0, 0.92))
        save(fig, f"cumulative_{col}", "Gross of trading costs.")

    h5 = tab(T_DIR, "H5_post_publication_decay")
    if h5 is not None and "post_sample_mean" in h5 and h5.post_sample_mean.notna().any():
        keep = h5[h5.strategy.isin(["Zhan average of 10", "Cao-Han IVOL 5-1 EW", "Cao-Han IVOL 5-1 VW"])]
        fig, ax = new("Before vs after each paper's sample", "Mean monthly return before and after each paper's sample ends (tradable)")
        ax = ax[0, 0]
        grouped(ax, [s.replace(" 5-1", "\n5-1").replace(" of 10", "\nof 10") for s in keep.strategy],
                [("In paper's sample", DARK, keep.in_sample_mean.values),
                 ("After paper's sample", AQUA, keep.post_sample_mean.values)], labels=True)
        zero(ax)
        pct_axis(ax)
        top_legend(ax)
        save(fig, "pre_vs_post_publication")


def factor_figs():
    a = tab(A_DIR, "H4a_alphas", index_col=0)
    if a is not None:
        a = a.loc[CHARS]
        fig, ax = new("Alphas under stock and option factor models",
                      "Monthly alpha of each 10-1 strategy (as-published sample, VW)")
        ax = ax[0, 0]
        grouped(ax, [NICE[c] for c in CHARS], [("Raw spread", PAPER, a["raw"].values),
                                                ("FF5 + momentum alpha", DARK, a["FF5+UMD"].values),
                                                ("IVOL + illiquidity option-factor alpha", AQUA, a["2 option factors"].values)])
        ax.tick_params(axis="x", labelsize=12)
        zero(ax)
        pct_axis(ax)
        top_legend(ax)
        save(fig, "factor_alphas", "Paper: average alpha 1.56% raw, 0.34% under the two option factors.")

    e = tab(A_DIR, "H4b_explanations_fama_macbeth", index_col=0)
    if e is not None:
        base = e[e.t_no_control.abs() >= 1.96]
        g = base.groupby("control").shrink.mean().reindex(["VRP", "MAX5", "VOLVOL", "all three"])
        fig, ax = new("How much each economic channel explains", "Average shrink in the characteristic's Fama-MacBeth slope after adding each control (as-published)")
        ax = ax[0, 0]
        bars = ax.bar(["Variance risk\npremium", "Lottery\n(MAX5)", "Vol of vol", "All three"], g.values, color=AQUA, width=0.55)
        bar_labels(ax, bars, g.values, fmt="{:.0f}%")
        pct_axis(ax, "y", 0)
        ax.axhline(0.26, color=PAPER, linestyle="--")
        ax.text(3.35, 0.26, " paper VRP 26%", color=INK2, va="bottom", fontsize=12)
        ax.axhline(0.34, color=PAPER, linestyle=":")
        ax.text(3.35, 0.34, " paper MAX 34%", color=INK2, va="bottom", fontsize=12)
        save(fig, "explanations_shrink")


def ml_figs():
    t, a = tab(T_DIR, "H6b_oos_signal_combination", index_col=0), tab(A_DIR, "H6b_oos_signal_combination", index_col=0)
    if t is None:
        return
    sigs = ["pred_ridge", "pred_lasso", "pred_enet", "pred_gbrt", "composite", "sig_IVOL"] + [f"sig_{c}" for c in CHARS]
    names = ["Ridge", "LASSO", "Elastic net", "Boosted trees", "Equal-wt composite", "IVOL"] + \
        [NICE[c].replace("\n", " ") for c in CHARS]
    keep = [i for i, s_ in enumerate(sigs) if s_ in t.index and (a is None or s_ in a.index)]
    sigs, names = [sigs[i] for i in keep], [names[i] for i in keep]
    fig, ax = new("Out-of-sample IC by signal",
                  "Average monthly rank correlation (IC) between predicted and realized writer returns, 2004-2024")
    ax = ax[0, 0]
    y = np.arange(len(sigs))
    h = 0.4
    ax.barh(y - h / 2, t.loc[sigs].ic_mean, h * 0.95, color=TRADE, label=LABEL["t"])
    if a is not None:
        ax.barh(y + h / 2, a.loc[sigs].ic_mean, h * 0.95, color=PUB, label=LABEL["a"])
    ax.set_yticks(y, names, fontsize=12)
    ax.invert_yaxis()
    style(ax, "x")
    ax.axvline(0, color=INK2)
    ax.legend(loc="lower right")
    save(fig, "ml_information_coefficient")

    fig, ax = new("Out-of-sample spreads, gross vs net",
                  f"10-1 spread, gross vs net of {int(C.BASE_COST * 100)}% effective spread (tradable, out of sample)")
    ax = ax[0, 0]
    pick, labs = zip(*[(s_, n_) for s_, n_ in (("pred_ridge", "Ridge"), ("pred_enet", "Elastic net"),
                                                ("pred_gbrt", "Boosted trees"), ("composite", "Composite"),
                                                ("sig_IVOL", "IVOL alone")) if s_ in t.index])
    pick = list(pick)
    grouped(ax, list(labs),
            [("Gross", "#9cc3f0", t.loc[pick].gross_spread.values), ("Net of costs", TRADE, t.loc[pick].net_spread.values)],
            labels=True)
    zero(ax)
    pct_axis(ax)
    top_legend(ax)
    save(fig, "ml_gross_vs_net")

    s = tab(T_DIR, "series_h6_oos", index_col=0, parse_dates=True)
    if s is not None:
        fig, ax = new("Cumulative net return of the out-of-sample strategies", "Tradable sample, net of costs, 2004-2024")
        ax = ax[0, 0]
        for col, c, lab, ls in (("pred_ridge_net", AQUA, "Ridge", "-"), ("pred_gbrt_net", TRADE, "Boosted trees", "-"),
                                ("composite_net", DARK, "Composite", "-"), ("sig_IVOL_net", PAPER, "IVOL alone", "--")):
            if col in s:
                cs = s[col].fillna(0).cumsum()
                ax.plot(cs.index, cs.values, color=c, linewidth=2.5, linestyle=ls, label=lab)
        zero(ax)
        pct_axis(ax, "y", 0)
        ax.legend(loc="lower left")
        save(fig, "ml_cumulative_net")

    iso = tab(T_DIR, "H6c_in_vs_out_of_sample", index_col=0)
    if iso is not None and len(iso):
        nice = {"ols": "OLS", "ridge": "Ridge", "lasso": "LASSO", "enet": "Elastic net", "gbrt": "Boosted trees"}
        models = [m for m in nice if m in iso.index]
        fig, axes = new("In-sample vs out-of-sample: how much of the fit is real",
                        "Same months (2004-2024), same portfolio rule; in-sample = one fit on all months (tradable sample)",
                        ncols=2)
        for ax, (col, title, is_pct) in zip(axes[0], (("ic_mean", "Information coefficient", False),
                                                       ("gross_sharpe", "Gross Sharpe ratio (annualized)", False))):
            grouped(ax, [nice[m] for m in models],
                    [("In-sample", PAPER, iso.loc[models, f"in_{col}"].values),
                     ("Out-of-sample", TRADE, iso.loc[models, f"out_{col}"].values)],
                    labels=True, fmt="{:.2f}", scale=1)
            zero(ax)
            ax.set_title(title, fontsize=15, pad=34)
            ax.tick_params(axis="x", labelsize=12)
            top_legend(ax)
        save(fig, "ml_in_vs_out_of_sample", "Exploratory: elastic net and boosted trees were added after the first results.")


def attrition_fig():
    att = tab(T_DIR, "attrition", index_col=0)
    if att is None:
        return
    noop = att.calls.diff().fillna(-1).eq(0)
    att = att[~noop]
    fig, ax = new("Building the sample", "Call option-months remaining after each filter, 1996-2024")
    ax = ax[0, 0]
    steps = [s.replace(" = CAO-HAN SAMPLE", "  [Cao-Han sample]").replace(" = ZHAN SAMPLE", "  [Zhan sample]").strip()
             for s in att.index]
    bars = ax.barh(steps[::-1], att.calls.values[::-1], color=TRADE, height=0.65)
    for b, v in zip(bars, att.calls.values[::-1]):
        ax.text(v, b.get_y() + b.get_height() / 2, f"  {v:,.0f}", va="center", fontsize=12, color=INK)
    ax.tick_params(axis="y", labelsize=12)
    style(ax, "x")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    save(fig, "sample_attrition", "Quote, volume and moneyness filters are applied in the SQL selection, so they remove nothing here.")


def main():
    if not T_DIR.exists():
        raise SystemExit("Run steps 4-5 first.")
    print("Figures ->", OUT)
    for f in OUT.glob("*.png"):
        f.unlink()
    df = pd.read_parquet(C.WORK / "analysis_panel.parquet")
    for name, fn in (("attrition", attrition_fig), ("panel", lambda: panel_figs(df)), ("H3", h3_figs),
                     ("H2/H7", h2_h7_figs), ("time series", time_series_figs), ("factors", factor_figs),
                     ("ML", ml_figs)):
        try:
            fn()
        except Exception as exc:   # one broken figure should not stop the rest
            print(f"  skipped {name}: {exc.__class__.__name__}: {exc}")
    with PdfPages(OUT / "all_figures.pdf") as pdf:
        for fig in FIGS:
            pdf.savefig(fig, facecolor="white")
    plt.close("all")
    print(f"{len(FIGS)} figures + all_figures.pdf")


if __name__ == "__main__":
    main()
