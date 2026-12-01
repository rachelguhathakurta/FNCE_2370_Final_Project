"""Q&A backup for the exit-date finding (runs locally in under a minute, no WRDS).

The headline says Zhan's spreads appear only when options that fail the filters at the exit date
are dropped. The obvious audience question: are the dropped options bad data, or options whose
stock moved? This prints:

  1. Why options fail at exit (first failing filter), how many, and what writers earned on them,
     overall and in decile 1 vs decile 10 (averaged over the 10 Zhan characteristics).
  2. How much of the tradable sample sits in the far tails (the -30% pile-up in the histogram).
  3. Zhan 10-1 VW spreads with returns winsorized at 1/99% each month vs raw, tradable and
     as-published. If tradable stays near zero after winsorizing, the result is not driven by
     a few extreme marks.

    python diag_exit_reasons.py              # reads data/work_real/analysis_panel.parquet
    RUN_TAG=synth python diag_exit_reasons.py
"""

import numpy as np
import pandas as pd

import config as C
from lib import options as O
from lib import stats as S

REASONS = ["survived", "stale exit quote", "zero bid at exit", "mid < $1/8 at exit", "S/K outside [0.8, 1.2] at exit"]


def exit_reason(df):
    r = pd.Series("survived", index=df.index)
    mny = ~df.exit_moneyness_m.between(*C.MONEYNESS)
    small = ~(df.exit_mid_m >= C.MIN_MID)
    nobid = ~(df.exit_bid_m > 0)
    stale = ~(df.exit_age_m == 0)
    for mask, name in ((mny, REASONS[4]), (small, REASONS[3]), (nobid, REASONS[2]), (stale, REASONS[1])):
        r = r.mask(mask.fillna(True).astype(bool), name)   # last assignment wins: stale > no bid > small > moneyness
    return r


def main():
    df = pd.read_parquet(C.WORK / "analysis_panel.parquet")
    calls = df[(df.cp_flag == "C") & df.zhan_ok.fillna(False).astype(bool)]
    d = calls[calls.date.between(pd.Timestamp(C.ZHAN_START), pd.Timestamp(C.ZHAN_END))].dropna(subset=["w_bh_m"]).copy()
    d["reason"] = exit_reason(d)
    kept = O.exit_filter(d, "zhan")
    assert (kept == (d.reason == "survived")).all(), "reason labels disagree with exit_filter"
    print(f"Zhan window, tradable calls: {len(d):,}\n")

    print("1. WHY OPTIONS FAIL AT EXIT (writer return, % per month)")
    t = d.groupby("reason").w_bh_m.agg(share="size", mean="mean", median="median")
    t["share"] = t["share"] / len(d)
    rows = []
    for ch, sign in C.ZHAN_CHARS.items():
        y = d.dropna(subset=[ch]).copy()
        y["_b"] = S.bins(y.assign(_s=sign * y[ch]), "_s", 10)
        for b in (1.0, 10.0):
            z = y[y._b == b]
            rows.append(z.reason.value_counts(normalize=True).rename(f"D{int(b)}"))
    by_dec = pd.concat(rows, axis=1).T.groupby(level=0).mean().T.fillna(0)
    t = t.join(by_dec).reindex([r for r in REASONS if r in t.index])
    out = t.copy()
    for c in ("share", "D1", "D10"):
        out[c] = (100 * out[c]).round(1).astype(str) + "%"
    for c in ("mean", "median"):
        out[c] = (100 * out[c]).round(2)
    print(out.rename(columns={"share": "share all", "D1": "share in D1", "D10": "share in D10"}).to_string(), "\n")
    print("   Read: if 'S/K outside' dominates the dropped group and loses most, the filter keeps the")
    print("   options whose stock did not move much, which is when delta-hedged writers win.\n")

    print("2. TAILS OF THE TRADABLE WRITER RETURN")
    x = d.w_bh_m
    print(f"   below -30%: {100 * (x < -0.30).mean():.2f}% of option-months, mean {100 * x[x < -0.30].mean():.1f}%")
    print(f"   above +25%: {100 * (x > 0.25).mean():.2f}% of option-months")
    print(f"   1st / 99th percentile: {100 * x.quantile(0.01):.1f}% / {100 * x.quantile(0.99):.1f}%\n")

    print("3. ZHAN 10-1 VW SPREADS, RAW vs WINSORIZED 1/99% (writer view, % per month)")
    res = {}
    for name, sample in (("tradable", d), ("as-published", d[kept])):
        w = S.winsorize(sample[["date", "w_bh_m"]], ["w_bh_m"], q=(0.01, 0.99)).w_bh_m
        sw = sample.assign(w_bh_w=w, cu_bh_w=sample.cu_bh_m)
        for lab, ret in (("raw", "w_bh_m"), ("winsorized", "w_bh_w")):
            col = {}
            for ch, sign in C.ZHAN_CHARS.items():
                _, sp = S.sort_spread(sw, ch, ret=ret, cost=ret.replace("w_", "cu_"), n=10, scheme="VW", sign=sign)
                col[ch] = S.nw_mean(sp)["mean"] if len(sp) > 12 else np.nan
            res[f"{name} {lab}"] = col
    r = 100 * pd.DataFrame(res)
    r.loc["average"] = r.mean()
    print(r.round(2).to_string())


if __name__ == "__main__":
    main()
