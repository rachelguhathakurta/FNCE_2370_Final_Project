"""STEP 5: analyze -> conclude -> communicate.

Assigns each hypothesis a verdict with the rules fixed in docs/RESEARCH_DESIGN.md, writes
output_<tag>/RESULTS.md, and draws slide-ready figures in output_<tag>/figures.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]       # categorical slots 1-3, fixed order
plt.rcParams.update({"font.size": 13, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 15, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "figure.dpi": 120})


def pct(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}%"


def num(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def tab(name):
    f = C.TABLES / f"{name}.csv"
    return pd.read_csv(f, index_col=0) if f.exists() else None


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIGS / name, dpi=150, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- verdicts

def v_h1(R):
    out = []
    for key, target, want in (("ch_call_month", C.TARGETS["ch_long_dh_call_month_mean"], -1),
                              ("zhan_call_month", C.TARGETS["zhan_write_bh_month_mean"], +1)):
        r = R["H1"][key]
        sig = np.sign(r["mean"]) == want and want * r["t"] >= 1.96
        close = abs(r["pooled_mean"] / target - 1) <= 0.4
        verdict = "Replicated (magnitude)" if sig and close else ("Replicated (qualitative)" if sig else "Not replicated")
        out.append((key, r, target, verdict))
    return out


def v_h2(R):
    s, fm = R["H2"]["sort"]["EW"], R["H2"]["fm_ivol"]
    ok = s["mean"] > 0 and s["t"] >= 1.96 and fm["coef"] < 0 and fm["t"] <= -1.96
    se = C.TARGETS["ch_fm_ivol_coef"] / C.TARGETS["ch_fm_ivol_t"]
    in_ci = abs(fm["coef"] - C.TARGETS["ch_fm_ivol_coef"]) <= 1.96 * abs(se)
    return "Replicated (magnitude)" if ok and in_ci else ("Replicated (qualitative)" if ok else "Not replicated")


def v_h3(R):
    rows = []
    for r in R["H3"]["vw"]:
        ok = r["spread_10_1"] > 0 and bool(r["fdr_pass"])
        rows.append((r, "Replicated (magnitude)" if ok and r["in_paper_ci"] else
                     ("Replicated (qualitative)" if ok else "Not replicated")))
    n = R["H3"]["n_fdr_right_sign"]
    return rows, ("Replicated" if n >= 8 else ("Partially replicated" if n >= 4 else "Not replicated"))


def v_h4(R):
    s = R["H4"]["summary"]
    raw = s["raw"]["avg_abs_alpha"]
    ff = s["FF5+UMD"]["avg_abs_alpha"] / raw if raw else np.nan
    of = s["2 option factors"]["avg_abs_alpha"] / raw if raw else np.nan
    a = ff >= 0.75
    b = of <= 0.4 and s["2 option factors"]["n_sig"] <= 2
    if s["raw"]["n_sig"] <= 2:   # nothing to explain: the factor test is not informative
        return "Not testable (the raw spreads are not significant to begin with)", ff, of, s
    v = "Replicated" if a and b else ("Partially replicated" if a or b else "Not replicated")
    return v, ff, of, s


def v_h5(R):
    avg = R["H5"]["avg_row"]
    if avg.get("post_sample_coef") is None:
        return "Not testable (no data after the paper's sample)"
    if avg.get("post_sample_mean") is not None and avg["post_sample_mean"] >= avg["in_sample_mean"]:
        return "Not supported"
    if avg["post_sample_coef"] < 0 and avg["post_sample_t"] <= -1.96:
        return "Supported"
    if R["H5"]["n_negative_post_sample"] >= 7:
        return "Supported (directional only, not significant)"
    return "Inconclusive (decline not distinguishable from zero)"


def v_h6(R):
    t = {r["signal"]: r for r in R["H6"]["table"]}
    ridge = t["pred_ridge"]
    gross_ok = ridge["gross_sharpe"] > R["H6"]["median_single_gross_sharpe"] and ridge["gross_t"] >= 1.96
    net_ok = ridge["net_sharpe"] > R["H6"]["median_single_net_sharpe"] and ridge["net_t"] >= 1.96
    return "Supported" if net_ok else ("Partially supported (gross only)" if gross_ok else "Not supported"), t


def v_h7(R):
    r = R["H7"]["IVOL|w_dh_m"]
    return ("Supported" if r["small-large"] > 0 and r["small-large t"] >= 1.96 else "Not supported"), r


# ----------------------------------------------------------------------------- figures

def figures(R):
    att = tab("attrition")
    if att is not None:
        fig, ax = plt.subplots(figsize=(12, 6))
        steps = list(att.index)[::-1]
        ax.barh(steps, att.calls.values[::-1], color=SERIES[0], height=0.6)
        for i, v in enumerate(att.calls.values[::-1]):
            ax.text(v, i, f"  {v:,.0f}", va="center", color=INK, fontsize=11)
        ax.set_title("Sample construction: call-months left after each filter")
        ax.set_xlabel("call option-months")
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        save(fig, "fig1_attrition.png")

    vw = tab("H3b_vw_spreads_vs_paper")
    if vw is not None:
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(vw))
        ax.bar(x - 0.2, 100 * vw.spread_10_1, 0.38, color=SERIES[0], label="Ours")
        ax.bar(x + 0.2, 100 * vw.paper_spread, 0.38, color=SERIES[1], label="Zhan et al. (2022)")
        ax.set_xticks(x, vw.index, rotation=0, fontsize=11)
        ax.set_ylabel("10-1 spread, % per month (Stock-VW)")
        ax.set_title("H3: characteristic spreads, our replication vs the paper")
        ax.axhline(0, color=INK2, linewidth=1)
        ax.legend(frameon=False)
        style(ax)
        save(fig, "fig2_zhan_spreads_vs_paper.png")

    ser = tab("series_strategy_spreads")
    if ser is not None:
        ser.index = pd.to_datetime(ser.index)
        fig, ax = plt.subplots(figsize=(12, 6))
        for col, label, color in (("ch_ivol_EW", "Cao-Han IVOL 5-1 (EW, daily hedged)", SERIES[0]),
                                  ("zhan_avg", "Zhan average of 10 strategies (VW)", SERIES[1])):
            c = 100 * ser[col].fillna(0).cumsum()
            ax.plot(c.index, c.values, color=color, linewidth=2, label=label)
            ax.text(c.index[-1], c.values[-1], f"  {label.split(' (')[0]}", color=INK, va="center", fontsize=11)
        for d, lab in ((C.CH_END, "Cao-Han sample ends"), (C.ZHAN_END, "Zhan sample ends"),
                       (C.ZHAN_PUBLIC, "Zhan published")):
            if pd.Timestamp(d) <= ser.index.max():
                ax.axvline(pd.Timestamp(d), color=INK2, linestyle="--", linewidth=1)
                ax.text(pd.Timestamp(d), ax.get_ylim()[1], f" {lab}", color=INK2, fontsize=10, va="top")
        ax.set_ylabel("cumulative monthly return, % (sum)")
        ax.set_title("H5: do the strategies keep working after publication?")
        ax.legend(frameon=False, loc="upper left")
        style(ax)
        save(fig, "fig3_cumulative_strategies.png")

    cost = tab("H3f_spreads_after_costs")
    if cost is not None:
        ks = [int(k * 100) for k in C.COST_FRACTIONS]
        both = [100 * cost[f"{k}% of quoted"].mean() for k in ks]
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(ks, both, color=SERIES[0], marker="o", markersize=8, linewidth=2,
                label="Both legs pay the spread (ours)")
        net = [100 * cost[c].mean() for c in ("net-of-legs 50%", "net-of-legs 100%")]
        ax.plot([0, 50, 100], [both[0]] + net, color=SERIES[1], marker="o", markersize=8, linewidth=2,
                label="Costs netted across legs")
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_xlabel("effective spread as % of quoted spread")
        ax.set_ylabel("average 10-1 spread, % per month")
        ax.set_title("H3 tradeability: average Zhan strategy after option trading costs")
        ax.legend(frameon=False)
        style(ax)
        save(fig, "fig4_costs.png")

    h6 = tab("series_h6_oos")
    if h6 is not None:
        h6.index = pd.to_datetime(h6.index)
        fig, ax = plt.subplots(figsize=(12, 6))
        for col, label, color in (("pred_ridge_net", "Ridge combination", SERIES[0]),
                                  ("composite_net", "Equal-weight composite", SERIES[1]),
                                  ("sig_IVOL_net", "IVOL alone", SERIES[2])):
            if col in h6:
                c = 100 * h6[col].fillna(0).cumsum()
                ax.plot(c.index, c.values, color=color, linewidth=2, label=label)
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_ylabel("cumulative net return, % (sum)")
        ax.set_title(f"H6: out-of-sample 10-1 strategies, net of {int(C.BASE_COST * 100)}% effective spread")
        ax.legend(frameon=False, loc="upper left")
        style(ax)
        save(fig, "fig5_h6_oos_net.png")

    h7 = R.get("H7", {}).get("IVOL|w_dh_m")
    if h7:
        fig, ax = plt.subplots(figsize=(10, 6))
        labels = ["small", "mid", "large", "top 50 by size"]
        vals = [100 * h7[k] for k in labels]
        ax.bar(labels, vals, color=SERIES[0], width=0.55)
        for i, k in enumerate(labels):
            ax.text(i, vals[i], f"{vals[i]:.2f}%\nt={h7[k + ' t']:.1f}", ha="center", va="bottom", color=INK, fontsize=11)
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_ylabel("IVOL quintile 5-1, % per month (EW)")
        ax.set_title("H7: where does the IVOL effect live? (size terciles)")
        style(ax)
        save(fig, "fig6_size.png")


# ----------------------------------------------------------------------------- report

def report(R):
    checks = pd.read_csv(C.CHECKS_FILE)
    L = []
    w = L.append
    meta = R["meta"]
    w("# Results: delta-hedged equity option return predictability\n")
    if meta["synthetic"]:
        w("> **SYNTHETIC RUN.** These numbers come from simulated data with planted effects (IVOL and CH "
          "only). They test the procedure, not the world. Do not present them as findings.\n")
    if meta.get("sample_mode") == "paper":
        w("> **AS-PUBLISHED SAMPLE.** Options are kept only if they still pass each paper's filters at the "
          "exit date. That uses information unavailable when the trade is opened, so these numbers reproduce "
          "the papers but are not tradable. The headline results are in `output_<tag>/RESULTS.md`.\n")
    else:
        w("> **IMPLEMENTABLE SAMPLE (headline).** No information from after the entry date is used. "
          "The as-published comparison is in `output_<tag>_as_published/RESULTS.md`.\n")
    w(f"Sample: {meta['first_month']} to {meta['last_month']}, {meta['call_months']:,} call option-months. "
      "Design, hypotheses and decision rules: `docs/RESEARCH_DESIGN.md` (fixed before results).\n")

    w("## 1. Question\nDo stock characteristics predict delta-hedged equity option returns, does that survive "
      "after publication, and can it be traded net of option spreads?\n")
    w("## 2. Procedure check (gate passed before testing)\n")
    w("| Group | Check | Value | Rule | Status |\n|---|---|---|---|---|")
    for _, c in checks.iterrows():
        w(f"| {c.group} | {c.check} | {c.value} | {c.rule} | {c.status} |")
    w("")

    w("## 3. Hypotheses: prediction, result, verdict\n")
    w("### H1. Delta-hedged returns are negative on average")
    for key, r, target, verdict in v_h1(R):
        label = "Cao-Han long daily-hedged call, month" if key.startswith("ch") else "Zhan buy-and-hold call writer, month"
        w(f"- {label}: ours {pct(r['pooled_mean'])} pooled (time-series mean {pct(r['mean'])}, "
          f"NW t = {num(r['t'])}, n = {r['n']:,}); paper {pct(target)}. **{verdict}**")
    r = R["H1"]["zhan_call_maturity"]
    w(f"- Context: held to expiry, writer earns {pct(r['pooled_mean'])} (paper 5.87%). Both papers' positions "
      "are delta-neutral at entry, so both measure theta minus gamma. Zhan's 3.50% against Cao-Han's 0.81% "
      "(writer side) is not explained by the definitions; see design doc section 2.\n")

    v = v_h2(R)
    s, fm = R["H2"]["sort"], R["H2"]["fm_ivol"]
    w("### H2. Higher IVOL, lower delta-hedged call returns (Cao-Han)")
    w(f"- IVOL quintile 5-1, short daily-hedged calls (Eq.1): EW {pct(s['EW']['mean'])} (t = {num(s['EW']['t'])}), "
      f"VW {pct(s['VW']['mean'])} (t = {num(s['VW']['t'])}); paper about 1.4% EW and about half VW. "
      f"Table 8's compounded return (winsorized): EW {pct(s['EW_compounded']['mean'])} "
      f"(t = {num(s['EW_compounded']['t'])}).")
    w(f"- Fama-MacBeth slope on IVOL (long, to expiry, with SYSVOL): {num(fm['coef'], 4)} (t = {num(fm['t'])}); "
      f"paper -0.0405 (t = -15.46). **{v}**\n")

    rows, overall = v_h3(R)
    w("### H3. Ten characteristics predict writer returns (Zhan Table 3)")
    w("| Characteristic | Ours 10-1 (VW) | t | FDR | Paper | Paper t | Verdict |\n|---|---|---|---|---|---|---|")
    for r, verdict in rows:
        w(f"| {r['char']} | {pct(r['spread_10_1'])} | {num(r['t_10_1'])} | {'pass' if r['fdr_pass'] else 'fail'} | "
          f"{pct(r['paper_spread'])} | {num(r['paper_t'])} | {verdict} |")
    h3 = R["H3"]
    w(f"\n{h3['n_fdr_right_sign']} of 10 pass FDR with the paper's sign; {h3['n_t3']} clear t >= 3. "
      f"**H3 overall: {overall}.**")
    w(f"- Costs: the average strategy earns {pct(h3['avg_spread_vw'])} at the midpoint, "
      f"{pct(h3['avg_spread_net_base'])} if both legs pay {int(C.BASE_COST * 100)}% of the quoted spread, "
      f"and {pct(h3['avg_spread_net_100'])} at 100%. Netting costs across legs instead (top-leg cost minus "
      f"bottom-leg cost) gives {pct(h3['avg_spread_net_of_legs_100'])} at 100%. Zhan's Table 6 magnitudes look "
      "closer to the netted version; a long-short pays the spread on both legs, so ours is the conservative "
      f"and, we argue, correct number. {h3['n_positive_net_base']} of 10 strategies stay significant at "
      f"{int(C.BASE_COST * 100)}%.")
    w(f"- Double sorts on known determinants (IVOL, Amihud, VOL_DEV, spread, size, BM, reversal, momentum, vega): "
      f"smallest t across all 90 cells = {num(h3['double_sort_min_t'])} (tables H3e).")
    dh = h3.get("daily_hedged", {})
    if dh:
        w(f"- Daily-hedged writer returns instead of buy-and-hold (Zhan's own robustness check): "
          f"{h3['n_daily_hedged_sig']} of 10 spreads positive with t >= 1.96; "
          + ", ".join(f"{k} {pct(v['mean'])} (t={num(v['t'])})" for k, v in dh.items()) + ".")
    mech = h3.get("mechanism", {})
    if mech:
        m = pd.DataFrame(mech).T
        w(f"- Exit-selection mechanism (table H3h): re-applying Zhan's filters at exit keeps on average "
          f"{pct(m.kept_share_D10.mean(), 0)} of decile-10 options against {pct(m.kept_share_D1.mean(), 0)} of decile 1. "
          f"The dropped decile-10 options returned {pct(m.dropped_mean_D10.mean())} on average to the writer. "
          f"The EW 10-1 spread averages {pct(m.spread_ew_all.mean())} on all options and "
          f"{pct(m.spread_ew_kept.mean())} on the survivors.")
    w("")

    v, ff, of, s = v_h4(R)
    w("### H4. Stock factors don't explain the spreads; two option factors do")
    w(f"- Average |alpha|: raw {pct(s['raw']['avg_abs_alpha'])}; FF5+UMD {pct(s['FF5+UMD']['avg_abs_alpha'])} "
      f"({num(ff)} x raw, {s['FF5+UMD']['n_sig']} significant); IVOL + illiquidity option factors "
      f"{pct(s['2 option factors']['avg_abs_alpha'])} ({num(of)} x raw, {s['2 option factors']['n_sig']} significant). "
      f"Paper: 1.56% raw, 0.34% under two option factors. Rule: FF >= 0.75 x raw and option factors <= 0.4 x raw "
      f"with <= 2 significant. **{v}**")
    w(f"- Stock factors used: {', '.join(R['H4']['stock_factors_used'])}.\n")

    w("### H4b. How much do economic channels explain? (Zhan Section 3)")
    for k, x in R["H4b"].items():
        w(f"- {k}: average shrink in characteristic slopes {pct(x['avg_shrink'], 0)} across {x['n_chars']} "
          f"characteristics that predict on their own; {x['still_sig']} still significant.")
    w("- Paper: VRP 26%, lottery (MAX) 34%, combined about 60-65%. Our VRP uses daily, not intraday, realized variance.\n")

    w("### H5 (ours). Decay after publication")
    w(f"**{v_h5(R)}**\n")
    w("| Strategy | In-sample mean | t | Post-sample change | t | MDE | Months post | Post-pub change | t |\n"
      "|---|---|---|---|---|---|---|---|---|")
    for r in R["H5"]["table"]:
        w(f"| {r['strategy']} | {pct(r.get('in_sample_mean'))} | {num(r.get('in_sample_t'))} | "
          f"{pct(r.get('post_sample_coef'))} | {num(r.get('post_sample_t'))} | {pct(r.get('post_sample_mde'))} | "
          f"{r.get('months_post_sample')} | {pct(r.get('post_pub_coef'))} | {num(r.get('post_pub_t'))} |")
    w("\nMDE = minimum detectable decline (2.8 x SE: 80% power at 5%). Changes smaller than the MDE are not "
      "evidence of no decay.\n")

    v, t = v_h6(R)
    w(f"### H6 (ours). Combining signals out of sample (from {R['H6']['first_oos_year']})")
    w("| Signal | IC | IC t | OOS R2 | Gross 10-1 | t | Gross Sharpe | Net 10-1 | t | Net Sharpe | Turnover |\n"
      "|---|---|---|---|---|---|---|---|---|---|---|")
    for name in ["pred_ridge", "pred_lasso", "pred_enet", "pred_ols", "pred_gbrt", "composite", "sig_IVOL"]:
        if name not in t:
            continue
        r = t[name]
        w(f"| {name} | {num(r['ic_mean'], 3)} | {num(r['ic_t'])} | {pct(r['oos_r2_cs'])} | {pct(r['gross_spread'])} | "
          f"{num(r['gross_t'])} | {num(r['gross_sharpe'])} | {pct(r['net_spread'])} | {num(r['net_t'])} | "
          f"{num(r['net_sharpe'])} | {pct(r['top_decile_turnover'], 0)} |")
    w(f"\nMedian single Zhan signal: gross Sharpe {num(R['H6']['median_single_gross_sharpe'])}, net Sharpe "
      f"{num(R['H6']['median_single_net_sharpe'])}. Composite after Zhan's sample (truly out of sample): "
      f"{pct(R['H6']['composite_post_zhan_net'].get('mean'))} net, t = {num(R['H6']['composite_post_zhan_net'].get('t'))}. "
      f"**{v}**\n")
    w("- Models: OLS, ridge (L2), LASSO (L1) and the equal-weight composite were pre-registered; ridge decides the verdict. "
      "Elastic net (L1 + L2) and gradient-boosted trees (nonlinear) were added after the first results and are exploratory.")
    iso = R["H6"].get("in_vs_out") or []
    if iso:
        w("\nIn-sample vs out-of-sample, same months (exploratory). In-sample = one fit on all months, so the model has seen "
          "the months it is scored on; out-of-sample = the walk-forward predictions above.\n")
        w("| Model | IC in | IC out | Gross 10-1 in | Gross 10-1 out | Gross Sharpe in | Gross Sharpe out | Net 10-1 in | Net 10-1 out |\n"
          "|---|---|---|---|---|---|---|---|---|")
        for r in iso:
            w(f"| {r['model']} | {num(r['in_ic_mean'], 3)} | {num(r['out_ic_mean'], 3)} | {pct(r['in_gross_spread'])} | "
              f"{pct(r['out_gross_spread'])} | {num(r['in_gross_sharpe'])} | {num(r['out_gross_sharpe'])} | "
              f"{pct(r['in_net_spread'])} | {pct(r['out_net_spread'])} |")
        w("")

    v, r = v_h7(R)
    w("### H7 (ours). Is predictability concentrated in small stocks?")
    w(f"- IVOL 5-1 (short daily-hedged calls, EW) by size tercile: small {pct(r['small'])} (t = {num(r['small t'])}), "
      f"mid {pct(r['mid'])}, large {pct(r['large'])} (t = {num(r['large t'])}); small minus large "
      f"{pct(r['small-large'])} (t = {num(r['small-large t'])}); 50 largest stocks {pct(r['top 50 by size'])} "
      f"(t = {num(r['top 50 by size t'])}). **{v}**")
    w("- Paper (Cao-Han Table 8 Panel C): 1.63% in the smallest size quintile, 0.32% in the largest. "
      "Our first-pass model traded 10 mega-caps only.\n")

    w("## 4. Conclusions\nFill in after reading the verdicts above: which results align with the papers, "
      "which only partially, and what that implies. Results that do not align become the new questions "
      "below (the loop back to 'construct a hypothesis').\n")
    w("## 5. New questions raised\n- \n")
    w("## 6. Figures\n" + "\n".join(f"- `figures/{p.name}`" for p in sorted(C.FIGS.glob("*.png"))))
    (C.OUT / "RESULTS.md").write_text("\n".join(L))


def main():
    R = json.loads((C.OUT / "results.json").read_text())
    figures(R)
    report(R)
    print("wrote", C.OUT / "RESULTS.md", "and", len(list(C.FIGS.glob("*.png"))), "figures")


if __name__ == "__main__":
    main()
