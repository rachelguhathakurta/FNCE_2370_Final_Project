"""STEP 3: "Is the procedure working?"  Gates that must pass before any hypothesis is tested.

  A. Engine in a known world: simulated Black-Scholes markets pushed through the REAL return
     code (lib.options.returns). If implied vol = true vol, the daily-hedged gain must average
     zero; if implied vol > true vol, option writers must earn a positive premium.
  B. Planted truth (synthetic run only): the pipeline must find the planted IVOL and CH effects
     and must not find many of the eight null characteristics.
  C. Data sanity: moneyness, maturity, stale exits, missing returns, our delta vs OptionMetrics.
  D. Replication gates (real data only): Cao-Han and Zhan headline means and sample size.

Exit code 1 if any check FAILS. Fix, re-run (the troubleshoot loop), and log the fix in
docs/RESEARCH_DESIGN.md section 8.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from lib import bs
from lib import options as O
from lib import stats as S

CHECKS = []


def check(group, name, value, ok, rule, warn_only=False, info=False):
    status = "INFO" if info else ("PASS" if ok else ("WARN" if warn_only else "FAIL"))
    CHECKS.append({"group": group, "check": name, "value": value, "rule": rule, "status": status})
    print(f"[{status}] {group} | {name}: {value} (rule: {rule})")


# ----------------------------------------------------------------------------- A. engine

def simulate_world(tmp, iv_mult, n_paths=400, sigma=0.30, r=0.02, seed=1):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2001-01-01", "2002-03-31")
    static = type("Static", (), {})()
    static.calendar = cal
    static.rf_daily = pd.Series(r / 252, index=cal)
    static.month_ends = pd.DatetimeIndex(pd.Series(cal).groupby(cal.to_period("M")).max().values)
    rows, paths, sec = [], [], []
    oid, secid = 1, 1
    for d0 in static.month_ends[:10]:
        e = cal.get_loc(d0)
        exdate = d0 + pd.Timedelta(days=50)
        last = int(np.searchsorted(cal.values, exdate.to_datetime64(), side="right") - 1)
        idx = np.arange(e, last + 1)
        dt = np.diff(np.r_[0, (cal[idx] - d0).days.values]) / 365.0
        for _ in range(n_paths):
            z = rng.standard_normal(len(idx))
            z[0] = 0
            S_ = 100 * np.exp(np.cumsum((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z))
            T = (exdate - cal[idx]).days.values / 365.0
            sec.append(pd.DataFrame({"secid": secid, "date": cal[idx], "close": S_, "cfadj": 1.0}))
            for cp in ("C", "P"):
                mid = bs.price(S_, 100.0, T, r, sigma * iv_mult, cp == "C")
                paths.append(pd.DataFrame({"optionid": oid, "secid": secid, "date": cal[idx],
                                           "best_bid": mid - 0.005, "best_offer": mid + 0.005,
                                           "impl_volatility": sigma * iv_mult, "cfadj": 1.0}))
                rows.append((secid, d0, oid, cp, exdate, 100.0, mid[0] - 0.005, mid[0] + 0.005,
                             sigma * iv_mult))
                oid += 1
            secid += 1
    sample = pd.DataFrame(rows, columns=["secid", "date", "optionid", "cp_flag", "exdate", "strike",
                                         "best_bid", "best_offer", "impl_volatility"])
    pd.concat(paths).to_parquet(tmp / "om_paths_2001.parquet", index=False)
    pd.concat(sec).to_parquet(tmp / "om_secprd_2001.parquet", index=False)
    return O.returns(sample, 2001, static)


def engine_checks():
    raw = C.RAW
    with tempfile.TemporaryDirectory() as t:
        C.RAW = Path(t)
        try:
            fair = simulate_world(C.RAW, 1.0)
            rich = simulate_world(C.RAW, 1.25, seed=2)
        finally:
            C.RAW = raw
    for cp in ("C", "P"):
        f = fair[fair.cp_flag == cp]
        m = {"mean": f.l_dh_m.mean(), "t": f.l_dh_m.mean() / f.l_dh_m.std() * np.sqrt(len(f))}
        check("A engine", f"IV = true vol, {cp}: mean daily-hedged gain",
              f"{m['mean']:.5f} (t={m['t']:.2f})", abs(m["t"]) < 3 and abs(m["mean"]) < 0.002,
              "|t| < 3 and |mean| < 0.2%")
        rch = rich[rich.cp_flag == cp]
        tr = rch.l_dh_m.mean() / rch.l_dh_m.std() * np.sqrt(len(rch))
        check("A engine", f"IV = 1.25 x true vol, {cp}: mean long daily-hedged return",
              f"{rch.l_dh_m.mean():.5f} (t={tr:.1f})", tr < -5, "negative, t < -5")
        tw = rch.w_bh_m.mean() / rch.w_bh_m.std() * np.sqrt(len(rch))
        check("A engine", f"IV = 1.25 x true vol, {cp}: mean buy-and-hold writer return",
              f"{rch.w_bh_m.mean():.5f} (t={tw:.1f})", tw > 3, "positive, t > 3")
    # Cao-Han Table 8 compounds H_{n+1}/H_n without financing, so it is not identical to -Eq.1
    # (different daily capital base, carry of about r x horizon) but must rank paths the same way.
    c = fair[fair.cp_flag == "C"].dropna(subset=["w_dhc_m", "l_dh_m"])
    rho = c[["w_dhc_m", "l_dh_m"]].corr("spearman").iloc[0, 1]
    check("A engine", "rank corr(compounded writer, -Eq.1 long), calls", f"{-rho:.3f}", -rho > 0.8,
          "> 0.8 (same ranking of paths)")
    rc = rich[rich.cp_flag == "C"].w_dhc_m.dropna()
    tc = rc.mean() / rc.std() * np.sqrt(len(rc))
    check("A engine", "IV = 1.25 x true vol: compounded writer return (calls)",
          f"{rc.mean():.5f} (t={tc:.1f})", tc > 5, "positive, t > 5")


# ----------------------------------------------------------------------------- B. planted truth

def planted_checks(df):
    calls = df[(df.cp_flag == "C") & df.zhan_ok]
    res = {}
    for ch, sign in C.ZHAN_CHARS.items():
        _, sp = S.sort_spread(calls, ch, n=10, scheme="EW", sign=sign)
        res[ch] = S.nw_mean(sp)
    _, sp = S.sort_spread(calls, "IVOL", n=10, scheme="EW")
    t_ivol = S.nw_mean(sp)["t"]
    check("B planted", "IVOL decile spread (planted +)", f"t={t_ivol:.2f}", t_ivol > 3, "t > 3")
    check("B planted", "CH decile spread (planted +)", f"t={res['CH']['t']:.2f}", res["CH"]["t"] > 2,
          "t > 2")
    nulls = [c for c in C.ZHAN_CHARS if c != "CH"]
    p = np.array([res[c]["p"] for c in nulls])
    false_disc = int(S.bh_fdr(p).sum())
    check("B planted", "null characteristics passing FDR", f"{false_disc} of {len(nulls)}",
          false_disc <= 2, "<= 2 of 9")


# ----------------------------------------------------------------------------- C. sanity

def sanity_checks(df):
    calls = df[df.cp_flag == "C"]
    check("C sanity", "mean / sd moneyness S/K", f"{calls.moneyness.mean():.3f} / {calls.moneyness.std():.3f}",
          abs(calls.moneyness.mean() - 1) < 0.02, "mean within 0.02 of 1 (papers: 1.00 / 0.04)")
    share = calls.dte.between(45, 55).mean()
    check("C sanity", "share of days-to-maturity in [45, 55]", f"{share:.2f}", share > 0.8,
          "> 0.8 (papers: 47-52)", warn_only=True)
    miss = calls.w_bh_m.isna().mean()
    check("C sanity", "share of call-months with missing month return", f"{miss:.3f}", miss < 0.05, "< 5%")
    stale = (calls.exit_age_m > 0).mean()
    check("C sanity", "share of exits using a carried-forward quote", f"{stale:.3f}", stale < 0.10,
          "< 10%", warn_only=True)
    ok = calls.dropna(subset=["delta", "bs_delta0"])
    corr = np.corrcoef(ok.delta, ok.bs_delta0)[0, 1] if len(ok) > 10 else np.nan
    check("C sanity", "corr(OptionMetrics delta, our BS delta)", f"{corr:.3f}", corr > 0.95, "> 0.95")
    per_month = calls.groupby("date").size()
    check("C sanity", "stocks per month (min / median)", f"{per_month.min()} / {int(per_month.median())}",
          per_month.median() >= C.MIN_STOCKS_PER_MONTH, f"median >= {C.MIN_STOCKS_PER_MONTH}")
    sc = calls.sc_dh_m.median()
    check("C sanity", f"median stock cost of daily hedging (at {C.STOCK_COST * 1e4:.0f} bp), % of capital",
          f"{100 * sc:.3f}%", sc < 0.005, "< 0.5% per month (vs 2-4% option spread costs)", warn_only=True)
    adj = calls.adj_dropped.mean()
    check("C sanity", "share dropped for split/contract adjustments", f"{adj:.4f}", adj < 0.02, "< 2%",
          warn_only=True)


# ----------------------------------------------------------------------------- D. replication gates

def replication_gates(df):
    """Same pre-registered bands. Evaluated on each paper's as-published sample (its own filters
    re-applied at the exit date), because the diagnostic showed that is what the papers report.
    The implementable (no look-ahead) values are printed as INFO for the record."""
    calls = df[df.cp_flag == "C"]
    ch = calls[calls.date.between(C.CH_START, C.CH_END)]                      # Cao-Han sample
    zh = calls[calls.zhan_ok & calls.date.between(C.ZHAN_START, C.ZHAN_END)]  # Zhan sample
    ch_p, zh_p = ch[O.exit_filter(ch, "cao-han")], zh[O.exit_filter(zh, "zhan")]
    v = ch_p.l_dh_m.mean()
    check("D replication", "Cao-Han mean long daily-hedged call, month, as-published sample (target -0.81%)",
          f"{v:.4f}", -0.012 <= v <= -0.005, "[-1.2%, -0.5%]")
    v = zh_p.w_bh_m.mean()
    check("D replication", "Zhan mean buy-and-hold writer return, month, as-published sample (target 3.50%)",
          f"{v:.4f}", 0.025 <= v <= 0.045, "[2.5%, 4.5%]")
    v = zh_p.w_bh_m.std()
    check("D replication", "Zhan sd of writer return, as-published sample (target 5.65%)", f"{v:.4f}",
          0.04 <= v <= 0.075, "[4%, 7.5%]", warn_only=True)
    check("D replication", "Cao-Han mean, implementable sample (no exit information)",
          f"{ch.l_dh_m.mean():.4f}, kept {len(ch_p) / max(len(ch), 1):.0%} in as-published", True, "", info=True)
    check("D replication", "Zhan mean, implementable sample (no exit information)",
          f"{zh.w_bh_m.mean():.4f}, kept {len(zh_p) / max(len(zh), 1):.0%} in as-published", True, "", info=True)
    n = ch.l_dh_m.notna().sum()
    check("D replication", "Cao-Han window call-months (target 213,640)", f"{n:,}",
          abs(n / 213_640 - 1) < 0.25, "within 25%", warn_only=True)
    n = zh.w_bh_m.notna().sum()
    check("D replication", "Zhan window call-months (target 186,220)", f"{n:,}",
          abs(n / C.TARGETS["zhan_n_option_months"] - 1) < 0.25, "within 25%", warn_only=True)


def main():
    df = pd.read_parquet(C.WORK / "analysis_panel.parquet")
    engine_checks()
    sanity_checks(df)
    if C.SYNTHETIC:
        planted_checks(df)
    else:
        replication_gates(df)
    out = pd.DataFrame(CHECKS)
    C.CHECKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(C.CHECKS_FILE, index=False)
    fails = (out.status == "FAIL").sum()
    print(f"\n{len(out)} checks: {fails} FAIL, {(out.status == 'WARN').sum()} WARN")
    if fails:
        print("Procedure NOT working. Troubleshoot before testing hypotheses:\n"
              "  units (decimals vs %), cfadj/split handling, delta sign for puts, horizon alignment\n"
              "  (entry at month-end t, exit at month-end t+1), filters vs attrition table, look-ahead.")
        sys.exit(1)


if __name__ == "__main__":
    main()
