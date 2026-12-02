# Results: delta-hedged equity option return predictability

> **IMPLEMENTABLE SAMPLE (headline).** No information from after the entry date is used. The as-published comparison is in `output_<tag>_as_published/RESULTS.md`.

Sample: 1996-01-31 to 2024-11-29, 178,241 call option-months. Design, hypotheses and decision rules: `docs/RESEARCH_DESIGN.md` (fixed before results).

## 1. Question
Do stock characteristics predict delta-hedged equity option returns, does that survive after publication, and can it be traded net of option spreads?

## 2. Procedure check (gate passed before testing)

| Group | Check | Value | Rule | Status |
|---|---|---|---|---|
| A engine | IV = true vol, C: mean daily-hedged gain | 0.00005 (t=0.30) | |t| < 3 and |mean| < 0.2% | PASS |
| A engine | IV = 1.25 x true vol, C: mean long daily-hedged return | -0.01338 (t=-92.9) | negative, t < -5 | PASS |
| A engine | IV = 1.25 x true vol, C: mean buy-and-hold writer return | 0.01408 (t=24.2) | positive, t > 3 | PASS |
| A engine | IV = true vol, P: mean daily-hedged gain | 0.00003 (t=0.21) | |t| < 3 and |mean| < 0.2% | PASS |
| A engine | IV = 1.25 x true vol, P: mean long daily-hedged return | -0.01236 (t=-92.9) | negative, t < -5 | PASS |
| A engine | IV = 1.25 x true vol, P: mean buy-and-hold writer return | 0.00981 (t=18.2) | positive, t > 3 | PASS |
| A engine | rank corr(compounded writer, -Eq.1 long), calls | 0.887 | > 0.8 (same ranking of paths) | PASS |
| A engine | IV = 1.25 x true vol: compounded writer return (calls) | 0.01778 (t=90.6) | positive, t > 5 | PASS |
| C sanity | mean / sd moneyness S/K | 0.983 / 0.063 | mean within 0.02 of 1 (papers: 1.00 / 0.04) | PASS |
| C sanity | share of days-to-maturity in [45, 55] | 0.99 | > 0.8 (papers: 47-52) | PASS |
| C sanity | share of call-months with missing month return | 0.009 | < 5% | PASS |
| C sanity | share of exits using a carried-forward quote | 0.006 | < 10% | PASS |
| C sanity | corr(OptionMetrics delta, our BS delta) | 1.000 | > 0.95 | PASS |
| C sanity | stocks per month (min / median) | 421 / 831 | median >= 50 | PASS |
| C sanity | median stock cost of daily hedging (at 5 bp), % of capital | 0.220% | < 0.5% per month (vs 2-4% option spread costs) | PASS |
| C sanity | share dropped for split/contract adjustments | 0.0086 | < 2% | PASS |
| D replication | Cao-Han mean long daily-hedged call, month, as-published sample (target -0.81%) | -0.0074 | [-1.2%, -0.5%] | PASS |
| D replication | Zhan mean buy-and-hold writer return, month, as-published sample (target 3.50%) | 0.0327 | [2.5%, 4.5%] | PASS |
| D replication | Zhan sd of writer return, as-published sample (target 5.65%) | 0.0537 | [4%, 7.5%] | PASS |
| D replication | Cao-Han mean, implementable sample (no exit information) | -0.0019, kept 81% in as-published | nan | INFO |
| D replication | Zhan mean, implementable sample (no exit information) | 0.0055, kept 75% in as-published | nan | INFO |
| D replication | Cao-Han window call-months (target 213,640) | 122,681 | within 25% | WARN |
| D replication | Zhan window call-months (target 186,220) | 106,256 | within 25% | WARN |

## 3. Hypotheses: prediction, result, verdict

### H1. Delta-hedged returns are negative on average
- Cao-Han long daily-hedged call, month: ours -0.19% pooled (time-series mean -0.21%, NW t = -1.15, n = 122,681); paper -0.81%. **Not replicated**
- Zhan buy-and-hold call writer, month: ours 0.55% pooled (time-series mean 0.57%, NW t = 3.26, n = 106,256); paper 3.50%. **Replicated (qualitative)**
- Context: held to expiry, writer earns 0.45% (paper 5.87%). Both papers' positions are delta-neutral at entry, so both measure theta minus gamma. Zhan's 3.50% against Cao-Han's 0.81% (writer side) is not explained by the definitions; see design doc section 2.

### H2. Higher IVOL, lower delta-hedged call returns (Cao-Han)
- IVOL quintile 5-1, short daily-hedged calls (Eq.1): EW 0.73% (t = 3.49), VW 0.29% (t = 1.31); paper about 1.4% EW and about half VW. Table 8's compounded return (winsorized): EW 0.47% (t = 1.46).
- Fama-MacBeth slope on IVOL (long, to expiry, with SYSVOL): -0.0222 (t = -7.84); paper -0.0405 (t = -15.46). **Replicated (qualitative)**

### H3. Ten characteristics predict writer returns (Zhan Table 3)
| Characteristic | Ours 10-1 (VW) | t | FDR | Paper | Paper t | Verdict |
|---|---|---|---|---|---|---|
| CFV | 0.00% | 0.01 | fail | 0.87% | 5.92 | Not replicated |
| CH | -0.04% | -0.15 | fail | 0.48% | 2.02 | Not replicated |
| DISP | -0.16% | -0.76 | fail | 1.51% | 10.94 | Not replicated |
| ISSUE_1Y | -0.16% | -0.85 | fail | 0.56% | 4.86 | Not replicated |
| ISSUE_5Y | 0.05% | 0.32 | fail | 0.73% | 7.98 | Not replicated |
| TEF | -0.60% | -2.07 | fail | 1.28% | 8.88 | Not replicated |
| PM | -0.50% | -2.02 | fail | 1.92% | 11.98 | Not replicated |
| LN_PRICE | 0.27% | 1.17 | fail | 4.67% | 25.17 | Not replicated |
| PROFIT | -0.33% | -1.19 | fail | 1.73% | 10.96 | Not replicated |
| ZS | -0.09% | -0.28 | fail | 1.85% | 10.73 | Not replicated |

0 of 10 pass FDR with the paper's sign; 0 clear t >= 3. **H3 overall: Not replicated.**
- Costs: the average strategy earns -0.16% at the midpoint, -1.47% if both legs pay 50% of the quoted spread, and -2.56% at 100%. Netting costs across legs instead (top-leg cost minus bottom-leg cost) gives -0.98% at 100%. Zhan's Table 6 magnitudes look closer to the netted version; a long-short pays the spread on both legs, so ours is the conservative and, we argue, correct number. 0 of 10 strategies stay significant at 50%.
- Double sorts on known determinants (IVOL, Amihud, VOL_DEV, spread, size, BM, reversal, momentum, vega): smallest t across all 90 cells = -3.12 (tables H3e).
- Daily-hedged writer returns instead of buy-and-hold (Zhan's own robustness check): 1 of 10 spreads positive with t >= 1.96; CFV 0.15% (t=1.45), CH 0.30% (t=1.83), DISP -0.11% (t=-0.61), ISSUE_1Y -0.15% (t=-1.16), ISSUE_5Y 0.05% (t=0.62), TEF -0.05% (t=-0.31), PM 0.18% (t=1.31), LN_PRICE 0.63% (t=3.64), PROFIT 0.11% (t=0.75), ZS -0.07% (t=-0.40).
- Exit-selection mechanism (table H3h): re-applying Zhan's filters at exit keeps on average 67% of decile-10 options against 80% of decile 1. The dropped decile-10 options returned -8.55% on average to the writer. The EW 10-1 spread averages 0.18% on all options and 2.75% on the survivors.

### H4. Stock factors don't explain the spreads; two option factors do
- Average |alpha|: raw 0.22%; FF5+UMD 0.26% (1.19 x raw, 1 significant); IVOL + illiquidity option factors 0.30% (1.34 x raw, 2 significant). Paper: 1.56% raw, 0.34% under two option factors. Rule: FF >= 0.75 x raw and option factors <= 0.4 x raw with <= 2 significant. **Not testable (the raw spreads are not significant to begin with)**
- Stock factors used: mktrf, smb, hml, rmw, cma, umd.

### H4b. How much do economic channels explain? (Zhan Section 3)
- MAX5: average shrink in characteristic slopes 24% across 2 characteristics that predict on their own; 1 still significant.
- VOLVOL: average shrink in characteristic slopes 9% across 2 characteristics that predict on their own; 1 still significant.
- VRP: average shrink in characteristic slopes 8% across 2 characteristics that predict on their own; 1 still significant.
- all three: average shrink in characteristic slopes 42% across 2 characteristics that predict on their own; 1 still significant.
- Paper: VRP 26%, lottery (MAX) 34%, combined about 60-65%. Our VRP uses daily, not intraday, realized variance.

### H5 (ours). Decay after publication
**Not supported**

| Strategy | In-sample mean | t | Post-sample change | t | MDE | Months post | Post-pub change | t |
|---|---|---|---|---|---|---|---|---|
| Zhan CFV 10-1 VW | 0.00% | 0.01 | -0.26% | -0.51 | 1.39% | 103 | 1.18% | 1.99 |
| Zhan CH 10-1 VW | -0.04% | -0.15 | 0.72% | 1.95 | 1.04% | 103 | -0.10% | -0.16 |
| Zhan DISP 10-1 VW | -0.16% | -0.76 | 0.26% | 0.61 | 1.20% | 103 | -0.06% | -0.12 |
| Zhan ISSUE_1Y 10-1 VW | -0.16% | -0.84 | 0.34% | 0.98 | 0.96% | 103 | 0.61% | 1.27 |
| Zhan ISSUE_5Y 10-1 VW | 0.05% | 0.31 | 0.59% | 1.45 | 1.15% | 103 | -0.80% | -1.38 |
| Zhan TEF 10-1 VW | -0.60% | -2.03 | 1.03% | 2.34 | 1.23% | 103 | 0.16% | 0.21 |
| Zhan PM 10-1 VW | -0.50% | -1.98 | 1.16% | 2.74 | 1.18% | 103 | 0.25% | 0.31 |
| Zhan LN_PRICE 10-1 VW | 0.27% | 1.15 | 0.24% | 0.46 | 1.44% | 103 | -0.26% | -0.34 |
| Zhan PROFIT 10-1 VW | -0.33% | -1.14 | 0.78% | 1.72 | 1.26% | 103 | 0.17% | 0.32 |
| Zhan ZS 10-1 VW | -0.09% | -0.29 | -0.20% | -0.42 | 1.36% | 103 | 0.79% | 1.41 |
| Zhan average of 10 | -0.16% | -1.23 | 0.47% | 1.84 | 0.71% | 103 | 0.19% | 0.49 |
| Cao-Han IVOL 5-1 EW | 0.73% | 3.35 | 0.25% | 0.88 | 0.79% | 181 | 0.11% | 0.35 |
| Cao-Han IVOL 5-1 VW | 0.29% | 1.27 | 0.31% | 1.20 | 0.73% | 181 | -0.02% | -0.12 |

MDE = minimum detectable decline (2.8 x SE: 80% power at 5%). Changes smaller than the MDE are not evidence of no decay.

### H6 (ours). Combining signals out of sample (from 2004)
| Signal | IC | IC t | OOS R2 | Gross 10-1 | t | Gross Sharpe | Net 10-1 | t | Net Sharpe | Turnover |
|---|---|---|---|---|---|---|---|---|---|---|
| pred_ridge | 0.090 | 14.58 | 0.15% | 0.91% | 4.76 | 1.04 | -0.38% | -2.08 | -0.44 | 73% |
| pred_lasso | 0.068 | 8.83 | 0.14% | 0.85% | 4.62 | 1.05 | -0.44% | -2.70 | -0.56 | 73% |
| pred_enet | 0.069 | 8.25 | 0.12% | 0.63% | 3.63 | 0.83 | -0.63% | -4.06 | -0.84 | 71% |
| pred_ols | 0.087 | 14.98 | 0.06% | 0.97% | 5.47 | 1.29 | -0.28% | -1.73 | -0.37 | 73% |
| pred_gbrt | 0.059 | 12.98 | 0.42% | 1.44% | 6.08 | 1.36 | -0.70% | -3.39 | -0.67 | 73% |
| composite | 0.129 | 17.80 | n/a | 0.41% | 1.95 | 0.46 | -1.29% | -5.47 | -1.37 | 45% |
| sig_IVOL | 0.158 | 22.12 | n/a | 0.91% | 4.20 | 0.91 | -0.59% | -2.79 | -0.59 | 80% |

Median single Zhan signal: gross Sharpe 0.23, net Sharpe -1.42. Composite after Zhan's sample (truly out of sample): -1.71% net, t = -3.70. **Partially supported (gross only)**

- Models: OLS, ridge (L2), LASSO (L1) and the equal-weight composite were pre-registered; ridge decides the verdict. Elastic net (L1 + L2) and gradient-boosted trees (nonlinear) were added after the first results and are exploratory.

In-sample vs out-of-sample, same months (exploratory). In-sample = one fit on all months, so the model has seen the months it is scored on; out-of-sample = the walk-forward predictions above.

| Model | IC in | IC out | Gross 10-1 in | Gross 10-1 out | Gross Sharpe in | Gross Sharpe out | Net 10-1 in | Net 10-1 out |
|---|---|---|---|---|---|---|---|---|
| ols | 0.117 | 0.087 | 1.19% | 0.97% | 1.45 | 1.29 | -0.08% | -0.28% |
| ridge | 0.121 | 0.090 | 1.22% | 0.91% | 1.48 | 1.04 | -0.04% | -0.38% |
| lasso | 0.119 | 0.068 | 1.25% | 0.85% | 1.53 | 1.05 | -0.02% | -0.44% |
| enet | 0.121 | 0.069 | 1.24% | 0.63% | 1.54 | 0.83 | -0.04% | -0.63% |
| gbrt | 0.098 | 0.059 | 2.62% | 1.44% | 2.64 | 1.36 | 0.15% | -0.70% |

### H7 (ours). Is predictability concentrated in small stocks?
- IVOL 5-1 (short daily-hedged calls, EW) by size tercile: small 1.63% (t = 8.43), mid 0.58%, large 0.14% (t = 1.28); small minus large 1.49% (t = 8.53); 50 largest stocks -0.02% (t = -0.19). **Supported**
- Paper (Cao-Han Table 8 Panel C): 1.63% in the smallest size quintile, 0.32% in the largest. Our first-pass model traded 10 mega-caps only.

## 4. Conclusions
Fill in after reading the verdicts above: which results align with the papers, which only partially, and what that implies. Results that do not align become the new questions below (the loop back to 'construct a hypothesis').

## 5. New questions raised
- 

## 6. Figures
- `figures/fig1_attrition.png`
- `figures/fig2_zhan_spreads_vs_paper.png`
- `figures/fig3_cumulative_strategies.png`
- `figures/fig4_costs.png`
- `figures/fig5_h6_oos_net.png`
- `figures/fig6_size.png`