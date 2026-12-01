"""Troubleshooting test for the replication gap in returns (runs locally in seconds, no WRDS).

Our averages are far below the papers' (Cao-Han long call -0.09% vs -0.81%; Zhan writer 0.55% vs
3.50%). Before changing anything, this prints the evidence that tells the candidate explanations
apart:

  1. Whole distribution vs each paper's Table 1 (a shift everywhere = construction or sample;
     a gap only in the mean = tails / a few crisis months).
  2. The variance risk premium in our sample: implied vol vs the volatility that was then realized.
     The hedged option return is roughly proportional to it, so if implied ~ realized here, a small
     return is the right answer for this sample, not a bug.
  3. Where the premium lives: by stock price and size bucket (both papers find it in cheap, small stocks).
  4. Year by year, and with the crisis years removed.

    python diag_returns.py            # reads data/work_real/analysis_panel.parquet
"""

import numpy as np
import pandas as pd

import config as C
from lib import options as O

PAPER = {   # Table 1 rows: mean, median, sd, p10, p25, p75, p90 (decimals)
    "Cao-Han long DH call, month": (-0.0081, -0.0092, 0.0513, -0.0547, -0.0286, 0.0090, 0.0376),
    "Cao-Han long DH call, maturity": (-0.0113, -0.0129, 0.0807, -0.0786, -0.0405, 0.0109, 0.0487),
    "Zhan writer BH call, month": (0.0350, 0.0332, 0.0565, -0.0145, 0.0128, 0.0584, 0.0912),
    "Zhan writer BH call, maturity": (0.0587, 0.0587, 0.1120, -0.0404, 0.0150, 0.1094, 0.1708),
}
COLS = ["mean", "median", "sd", "p10", "p25", "p75", "p90"]


def dist(x):
    x = x.dropna()
    return [x.mean(), x.median(), x.std(), x.quantile(0.1), x.quantile(0.25), x.quantile(0.75), x.quantile(0.9)]


def pct(df):
    return (100 * df).round(2)


def main():
    df = pd.read_parquet(C.WORK / "analysis_panel.parquet")
    calls = df[df.cp_flag == "C"].copy()
    ch = calls[calls.date.between(C.CH_START, C.CH_END)]
    zh = calls[calls.zhan_ok & calls.date.between(C.ZHAN_START, C.ZHAN_END)] if "zhan_ok" in calls else \
        calls[calls.date.between(C.ZHAN_START, C.ZHAN_END)]
    print(f"Cao-Han window calls: {len(ch):,} (paper 213,640)   Zhan window calls: {len(zh):,} (paper 186,220)\n")

    print("1. DISTRIBUTION vs PAPER (% per period)")
    rows = {}
    for name, (d, col) in {"Cao-Han long DH call, month": (ch, "l_dh_m"),
                           "Cao-Han long DH call, maturity": (ch, "l_dh_x"),
                           "Zhan writer BH call, month": (zh, "w_bh_m"),
                           "Zhan writer BH call, maturity": (zh, "w_bh_x")}.items():
        rows[f"{name} | ours"] = dist(d[col])
        rows[f"{name} | paper"] = list(PAPER[name])
    print(pct(pd.DataFrame(rows, index=COLS).T).to_string(), "\n")
    for name, (d, col) in {"Cao-Han": (ch, "l_dh_m"), "Zhan": (zh, "w_bh_m")}.items():
        x = d[col].dropna()
        lo, hi = x.quantile([0.01, 0.99])
        print(f"{name}: share positive {100 * (x > 0).mean():.1f}%, 1%-trimmed mean {100 * x[(x > lo) & (x < hi)].mean():.2f}%, "
              f"mean of monthly averages {100 * d.groupby('date')[col].mean().mean():.2f}%")

    print("\n2. VARIANCE RISK PREMIUM: implied vol at entry vs vol realized over the holding month")
    nxt = calls[["secid", "mi", "RV1"]].copy()
    nxt["mi"] = nxt.mi - 1
    v = ch.merge(nxt.rename(columns={"RV1": "RV_next"}), on=["secid", "mi"], how="left")
    v = v.dropna(subset=["impl_volatility", "RV_next"])
    print(f"  Cao-Han window: mean implied {v.impl_volatility.mean():.3f}, mean realized next month "
          f"{v.RV_next.mean():.3f}, mean gap {v.impl_volatility.mean() - v.RV_next.mean():+.3f}, "
          f"median gap {(v.impl_volatility - v.RV_next).median():+.3f}, share implied > realized "
          f"{100 * (v.impl_volatility > v.RV_next).mean():.0f}%  (n={len(v):,})")
    print("  Rule of thumb: an ATM 50-day call needs a gap of roughly 4-5 vol points for a -0.8% month.")
    corr = v[["l_dh_m"]].assign(gap=v.impl_volatility ** 2 - v.RV_next ** 2).corr().iloc[0, 1]
    print(f"  corr(long DH return, implied^2 - realized^2) = {corr:+.2f}  (should be clearly negative)")

    print("\n3. WHERE THE PREMIUM LIVES (Cao-Han window, mean long DH call, %)")
    ch = ch.assign(price_bucket=pd.cut(ch.crsp_prc, [0, 5, 10, 20, 50, np.inf],
                                       labels=["<5", "5-10", "10-20", "20-50", ">50"]),
                   size_q=ch.groupby("date").LN_ME.transform(lambda s: pd.qcut(s, 5, labels=False, duplicates="drop") + 1))
    print(pct(ch.groupby("price_bucket", observed=True).l_dh_m.agg(["mean", "median"])).assign(
        n=ch.groupby("price_bucket", observed=True).size()).to_string())
    print(pct(ch.groupby("size_q").l_dh_m.agg(["mean", "median"])).assign(n=ch.groupby("size_q").size()).to_string())

    print("\n4. BY YEAR (mean long DH call, Cao-Han sample; mean writer BH, Zhan sample; %)")
    by = pd.DataFrame({"Cao-Han long DH": calls.groupby(calls.date.dt.year).l_dh_m.mean(),
                       "Zhan writer BH": (calls[calls.zhan_ok] if "zhan_ok" in calls else calls)
                       .groupby(calls.date.dt.year).w_bh_m.mean()})
    print(pct(by).T.to_string())
    calm = ch[~ch.date.dt.year.isin([1998, 2000, 2001, 2002, 2008])]
    print(f"\nCao-Han window without 1998, 2000-02, 2008: mean long DH {100 * calm.l_dh_m.mean():.2f}%")

    print("\n5. MONEYNESS: entry S/K bucket (Cao-Han window, long DH call, %). Ours mean S/K "
          f"{ch.moneyness.mean():.3f} vs paper 1.006")
    mb = pd.cut(ch.moneyness, [0.8, 0.95, 0.975, 1.025, 1.05, 1.2], labels=["<.95 (OTM)", ".95-.975", "ATM +-2.5%",
                                                                             "1.025-1.05", ">1.05 (ITM)"])
    print(pct(ch.groupby(mb, observed=True).l_dh_m.agg(["mean", "median", "std"])).assign(
        n=ch.groupby(mb, observed=True).size()).to_string())

    print("\n6. EXIT-CONDITIONING TEST. Hypothesis: the papers' thin tails come from keeping only options that"
          "\n   still pass the filters at the EXIT date. That drops big-move paths, which are long-gamma wins"
          "\n   (fat right tail of long DH) and writer losses (fat left tail of writer BH). Prediction if true:"
          "\n   conditioning moves Cao-Han toward -0.81% and Zhan toward 3.50%, and shrinks the tails toward the paper's.")
    if "exit_moneyness_m" not in calls:
        print("   (exit columns missing: re-run step1 and step2 first)")
        return
    rows = {}
    for name, d, col in (("Cao-Han long DH", ch, "l_dh_m"), ("Zhan writer BH", zh, "w_bh_m")):
        a = d.dropna(subset=[col])
        m = a.exit_moneyness_m.between(0.8, 1.2)
        q = (a.exit_bid_m > 0) & (a.exit_age_m == 0)
        own = O.exit_filter(a, "zhan" if name.startswith("Zhan") else "cao-han")
        for label, sub in (("all", a), ("exit S/K in [0.8,1.2]", a[m]), ("+ exit quote, bid > 0", a[m & q]),
                           ("paper's own filters at exit", a[own])):
            x = sub[col]
            rows[(name, label)] = {"share kept": len(sub) / len(a), "mean": x.mean(), "median": x.median(),
                                   "sd": x.std(), "p10": x.quantile(0.1), "p90": x.quantile(0.9)}
    t = pd.DataFrame(rows).T
    t[["mean", "median", "sd", "p10", "p90"]] *= 100
    t["share kept"] *= 100
    print(t.round(2).to_string())
    print("   Papers: Cao-Han mean -0.81 sd 5.13 p10 -5.47 p90 3.76 | Zhan mean 3.50 sd 5.65 p10 -1.45 p90 9.12")


if __name__ == "__main__":
    main()
