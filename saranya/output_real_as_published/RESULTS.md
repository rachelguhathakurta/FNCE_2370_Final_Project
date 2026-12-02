# Results: delta-hedged equity option return predictability

> **AS-PUBLISHED SAMPLE.** Options are kept only if they still pass each paper's filters at the exit date. That uses information unavailable when the trade is opened, so these numbers reproduce the papers but are not tradable. The headline results are in `output_<tag>/RESULTS.md`.

Sample: 1996-01-31 to 2024-11-29, 134,578 call option-months. Design, hypotheses and decision rules: `docs/RESEARCH_DESIGN.md` (fixed before results).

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
- Cao-Han long daily-hedged call, month: ours -0.74% pooled (time-series mean -0.69%, NW t = -3.93, n = 99,893); paper -0.81%. **Replicated (magnitude)**
- Zhan buy-and-hold call writer, month: ours 3.27% pooled (time-series mean 3.62%, NW t = 15.70, n = 80,076); paper 3.50%. **Replicated (magnitude)**
- Context: held to expiry, writer earns 3.13% (paper 5.87%). Both papers' positions are delta-neutral at entry, so both measure theta minus gamma. Zhan's 3.50% against Cao-Han's 0.81% (writer side) is not explained by the definitions; see design doc section 2.

### H2. Higher IVOL, lower delta-hedged call returns (Cao-Han)
- IVOL quintile 5-1, short daily-hedged calls (Eq.1): EW 1.17% (t = 6.53), VW 0.63% (t = 3.24); paper about 1.4% EW and about half VW. Table 8's compounded return (winsorized): EW 1.37% (t = 6.13).
- Fama-MacBeth slope on IVOL (long, to expiry, with SYSVOL): -0.0284 (t = -11.10); paper -0.0405 (t = -15.46). **Replicated (qualitative)**

### H3. Ten characteristics predict writer returns (Zhan Table 3)
| Characteristic | Ours 10-1 (VW) | t | FDR | Paper | Paper t | Verdict |
|---|---|---|---|---|---|---|
| CFV | 1.57% | 7.16 | pass | 0.87% | 5.92 | Replicated (qualitative) |
| CH | 1.44% | 4.81 | pass | 0.48% | 2.02 | Replicated (qualitative) |
| DISP | 1.74% | 8.61 | pass | 1.51% | 10.94 | Replicated (magnitude) |
| ISSUE_1Y | 1.06% | 6.72 | pass | 0.56% | 4.86 | Replicated (qualitative) |
| ISSUE_5Y | 0.89% | 7.24 | pass | 0.73% | 7.98 | Replicated (magnitude) |
| TEF | 2.47% | 9.75 | pass | 1.28% | 8.88 | Replicated (qualitative) |
| PM | 2.85% | 12.59 | pass | 1.92% | 11.98 | Replicated (qualitative) |
| LN_PRICE | 3.49% | 12.25 | pass | 4.67% | 25.17 | Replicated (qualitative) |
| PROFIT | 2.59% | 12.59 | pass | 1.73% | 10.96 | Replicated (qualitative) |
| ZS | -0.35% | -1.34 | fail | 1.85% | 10.73 | Not replicated |

9 of 10 pass FDR with the paper's sign; 9 clear t >= 3. **H3 overall: Replicated.**
- Costs: the average strategy earns 1.77% at the midpoint, 0.55% if both legs pay 50% of the quoted spread, and -0.45% at 100%. Netting costs across legs instead (top-leg cost minus bottom-leg cost) gives 1.08% at 100%. Zhan's Table 6 magnitudes look closer to the netted version; a long-short pays the spread on both legs, so ours is the conservative and, we argue, correct number. 6 of 10 strategies stay significant at 50%.
- Double sorts on known determinants (IVOL, Amihud, VOL_DEV, spread, size, BM, reversal, momentum, vega): smallest t across all 90 cells = -5.20 (tables H3e).
- Daily-hedged writer returns instead of buy-and-hold (Zhan's own robustness check): 7 of 10 spreads positive with t >= 1.96; CFV 0.42% (t=3.67), CH 0.64% (t=4.59), DISP 0.22% (t=1.40), ISSUE_1Y 0.09% (t=0.93), ISSUE_5Y 0.23% (t=3.38), TEF 0.68% (t=5.57), PM 1.10% (t=11.67), LN_PRICE 1.19% (t=3.82), PROFIT 0.81% (t=6.47), ZS -0.09% (t=-0.53).

### H4. Stock factors don't explain the spreads; two option factors do
- Average |alpha|: raw 1.84%; FF5+UMD 1.83% (0.99 x raw, 9 significant); IVOL + illiquidity option factors 0.36% (0.19 x raw, 0 significant). Paper: 1.56% raw, 0.34% under two option factors. Rule: FF >= 0.75 x raw and option factors <= 0.4 x raw with <= 2 significant. **Replicated**
- Stock factors used: mktrf, smb, hml, rmw, cma, umd.

### H4b. How much do economic channels explain? (Zhan Section 3)
- MAX5: average shrink in characteristic slopes 42% across 10 characteristics that predict on their own; 10 still significant.
- VOLVOL: average shrink in characteristic slopes 2% across 10 characteristics that predict on their own; 10 still significant.
- VRP: average shrink in characteristic slopes 6% across 10 characteristics that predict on their own; 10 still significant.
- all three: average shrink in characteristic slopes 64% across 10 characteristics that predict on their own; 9 still significant.
- Paper: VRP 26%, lottery (MAX) 34%, combined about 60-65%. Our VRP uses daily, not intraday, realized variance.

### H5 (ours). Decay after publication
**Not supported**

| Strategy | In-sample mean | t | Post-sample change | t | MDE | Months post | Post-pub change | t |
|---|---|---|---|---|---|---|---|---|
| Zhan CFV 10-1 VW | 1.57% | 6.90 | 0.75% | 1.42 | 1.47% | 103 | 0.44% | 0.65 |
| Zhan CH 10-1 VW | 1.44% | 4.53 | 0.82% | 2.06 | 1.11% | 103 | 1.02% | 1.76 |
| Zhan DISP 10-1 VW | 1.74% | 8.35 | 0.40% | 1.07 | 1.04% | 103 | -0.02% | -0.04 |
| Zhan ISSUE_1Y 10-1 VW | 1.06% | 6.47 | 0.46% | 1.14 | 1.14% | 103 | 1.00% | 1.98 |
| Zhan ISSUE_5Y 10-1 VW | 0.89% | 7.01 | 0.61% | 1.83 | 0.94% | 103 | 0.89% | 2.35 |
| Zhan TEF 10-1 VW | 2.47% | 9.08 | 0.11% | 0.23 | 1.32% | 103 | 1.03% | 1.21 |
| Zhan PM 10-1 VW | 2.85% | 11.93 | 0.43% | 1.05 | 1.15% | 103 | 0.73% | 1.29 |
| Zhan LN_PRICE 10-1 VW | 3.49% | 11.55 | -0.34% | -0.64 | 1.47% | 103 | 1.49% | 2.70 |
| Zhan PROFIT 10-1 VW | 2.59% | 11.94 | 0.72% | 1.73 | 1.16% | 103 | 0.14% | 0.27 |
| Zhan ZS 10-1 VW | -0.35% | -1.31 | 0.37% | 0.87 | 1.18% | 103 | 0.53% | 1.41 |
| Zhan average of 10 | 1.77% | 12.36 | 0.43% | 1.58 | 0.77% | 103 | 0.73% | 2.00 |
| Cao-Han IVOL 5-1 EW | 1.17% | 6.23 | -0.17% | -0.78 | 0.63% | 181 | 0.44% | 1.79 |
| Cao-Han IVOL 5-1 VW | 0.63% | 3.15 | -0.10% | -0.40 | 0.74% | 181 | 0.19% | 0.89 |

MDE = minimum detectable decline (2.8 x SE: 80% power at 5%). Changes smaller than the MDE are not evidence of no decay.

### H6 (ours). Combining signals out of sample (from 2004)
| Signal | IC | IC t | OOS R2 | Gross 10-1 | t | Gross Sharpe | Net 10-1 | t | Net Sharpe | Turnover |
|---|---|---|---|---|---|---|---|---|---|---|
| pred_ridge | 0.434 | 47.75 | 14.96% | 6.76% | 19.91 | 6.75 | 4.67% | 16.17 | 5.17 | 75% |
| pred_lasso | 0.447 | 48.04 | 15.10% | 7.04% | 20.47 | 6.99 | 5.12% | 17.22 | 5.63 | 73% |
| pred_enet | 0.446 | 48.01 | 14.86% | 7.09% | 20.82 | 7.11 | 5.14% | 17.47 | 5.74 | 73% |
| pred_ols | 0.444 | 48.62 | 14.99% | 6.60% | 18.37 | 6.42 | 4.70% | 15.04 | 5.06 | 76% |
| pred_gbrt | 0.449 | 48.60 | 23.58% | 7.02% | 20.00 | 6.95 | 5.11% | 16.69 | 5.57 | 73% |
| composite | 0.303 | 36.27 | n/a | 3.64% | 18.31 | 5.65 | 2.11% | 11.82 | 3.54 | 62% |
| sig_IVOL | 0.339 | 39.20 | n/a | 3.75% | 14.20 | 4.80 | 2.43% | 10.23 | 3.39 | 89% |

Median single Zhan signal: gross Sharpe 3.09, net Sharpe 1.34. Composite after Zhan's sample (truly out of sample): 2.60% net, t = 9.82. **Supported**

- Models: OLS, ridge (L2), LASSO (L1) and the equal-weight composite were pre-registered; ridge decides the verdict. Elastic net (L1 + L2) and gradient-boosted trees (nonlinear) were added after the first results and are exploratory.

In-sample vs out-of-sample, same months (exploratory). In-sample = one fit on all months, so the model has seen the months it is scored on; out-of-sample = the walk-forward predictions above.

| Model | IC in | IC out | Gross 10-1 in | Gross 10-1 out | Gross Sharpe in | Gross Sharpe out | Net 10-1 in | Net 10-1 out |
|---|---|---|---|---|---|---|---|---|
| ols | 0.442 | 0.444 | 6.55% | 6.60% | 6.30 | 6.42 | 4.73% | 4.70% |
| ridge | 0.442 | 0.434 | 6.55% | 6.76% | 6.30 | 6.75 | 4.73% | 4.67% |
| lasso | 0.442 | 0.447 | 6.55% | 7.04% | 6.30 | 6.99 | 4.73% | 5.12% |
| enet | 0.442 | 0.446 | 6.55% | 7.09% | 6.30 | 7.11 | 4.73% | 5.14% |
| gbrt | 0.461 | 0.449 | 7.39% | 7.02% | 7.22 | 6.95 | 5.48% | 5.11% |

### H7 (ours). Is predictability concentrated in small stocks?
- IVOL 5-1 (short daily-hedged calls, EW) by size tercile: small 1.86% (t = 10.67), mid 0.61%, large 0.24% (t = 2.23); small minus large 1.62% (t = 9.58); 50 largest stocks 0.01% (t = 0.17). **Supported**
- Paper (Cao-Han Table 8 Panel C): 1.63% in the smallest size quintile, 0.32% in the largest. Our first-pass model traded 10 mega-caps only.

## 4. Conclusions
Fill in after reading the verdicts above: which results align with the papers, which only partially, and what that implies. Results that do not align become the new questions below (the loop back to 'construct a hypothesis').

## 5. New questions raised
- 

## 6. Figures
- `figures/fig2_zhan_spreads_vs_paper.png`
- `figures/fig3_cumulative_strategies.png`
- `figures/fig4_costs.png`
- `figures/fig5_h6_oos_net.png`
- `figures/fig6_size.png`