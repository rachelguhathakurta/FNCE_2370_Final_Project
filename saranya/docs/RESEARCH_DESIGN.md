# Research design: what predicts delta-hedged equity option returns, and does it last?

FNCE 2370 term project. This document is written **before** looking at results. Hypotheses, tests and decision rules below are fixed; any change after seeing data is logged in section 8 with a reason.

The structure follows the scientific method: question, background, hypotheses, experiment, procedure check, analysis, communication.

---

## 1. Question

Do characteristics of the underlying stock predict the cross-section of **delta-hedged** equity option returns? If so:
- Does the predictability **survive out of sample**, after the papers that found it were written?
- Can it be **traded net of option bid-ask spreads**?

Why delta-hedged: hedging out the stock's price exposure leaves the part of the option return that compensates the option seller for volatility, jump and inventory risk. If options were redundant (Black-Scholes world), that return would be zero on average and unpredictable.

## 2. Background research

| | Cao & Han (2013, JFE) | Zhan, Han, Cao & Tong (2022, RFS) |
|---|---|---|
| Finding | Delta-hedged call returns are negative on average and fall with stock idiosyncratic volatility (IVOL) | 10 stock characteristics predict returns to writing delta-hedged calls; spreads are not explained by stock factors but are by two option factors (IVOL, illiquidity) |
| Sample | Jan 1996 to Oct 2009, about 1,514 stocks a month | Jan 1996 to Apr 2016, about 763 stocks a month |
| Option | Each month-end, one call (and put) per stock: shortest maturity over 1 month (about 50 days), closest to at-the-money | Same |
| Hedge | Rebalanced daily with Black-Scholes delta from implied vol | Buy and hold for one month, no rebalancing |
| Return | Eq. 1 gain (self-financing, financing at the risk-free rate), divided by (Delta x S − C) | Writer's investment Delta x S − C at entry, value Delta x S − C one month later |
| Headline | Mean long delta-hedged call −0.81%/month; IVOL quintile 5−1 (short side) 1.4%/month equal-weighted | Mean writer return 3.50%/month; average 10−1 spread 1.56%/month; annualized Sharpe about 2.4; two option factors cut average alpha to 0.34% |
| Story | Dealers charge more for options that are costly to hedge (limits to arbitrage, Garleanu-Pedersen-Poteshman demand pressure) | Same channels explain about two-thirds; the rest is "puzzling" |

**Why the two returns differ in level (open question).** At entry, both positions are delta-neutral, so the stock's first-order move cancels. Both returns then measure the same thing: theta earned minus gamma lost.
- Cao-Han subtract financing at the risk-free rate, so theirs is an excess return.
- Zhan's buy-and-hold is a raw return, and it picks up second-order exposure as delta drifts during the month.
- Neither difference explains 3.50% (Zhan) against 0.81% (Cao-Han, writer side), on overlapping samples by overlapping authors. Black-Scholes algebra says the two should be close. We treat Zhan's 3.50% level as something to explain, not as ground truth.

**Concepts used below.**
- **Newey-West t-stat:** a t-stat whose standard error allows for autocorrelation in the monthly return series.
- **Fama-MacBeth:** run a cross-sectional regression each month and test whether the time series of slopes averages to non-zero.
- **Dependent double sort:** sort on a control first, then on the signal within each control group, so the signal's spread is measured holding the control roughly fixed.
- **FDR (Benjamini-Hochberg):** controls the expected share of false discoveries when testing many signals at once.

## 3. Hypotheses, tests and decision rules

Statistical conventions, all fixed in advance:
- Monthly returns.
- Newey-West standard errors with lag floor(4 (T/100)^(2/9)).
- Characteristics winsorized at 0.5% and 99.5% each month.
- Deciles formed each month among optionable stocks.
- Three weighting schemes: Stock-VW (by market cap), EW and Option-VW (by open-interest value). Stock-VW is the headline, as in Zhan.

**Verdict scale.**
- **Replicated (magnitude):** same sign, significant, and our estimate lies inside the paper's 95% CI. The paper's SE is its estimate divided by its t-stat.
- **Replicated (qualitative):** same sign and significant, but outside that CI.
- **Not replicated:** wrong sign or not significant.
- For our own hypotheses: **Supported**, **Partially supported** or **Not supported**, using the rule stated in each hypothesis.

### Replication hypotheses

**H1. Delta-hedged option returns are negative on average** (Cao-Han Table 1, Zhan Table 1).
- *Test:* time-series mean of monthly cross-sectional mean returns, Newey-West t, within each paper's window.
- *Prediction:* long daily-hedged call to month-end −0.81% (to maturity −1.13%). Buy-and-hold writer 3.50%/month to month-end, 5.87% to maturity.
- *Rule:* replicated if sign is right and |t| ≥ 1.96. Magnitude judged against the targets with a ±40% band, since the paper reports no SE for the mean.

**H2. Higher IVOL means lower delta-hedged call returns** (Cao-Han Tables 2 and 8).
- *Tests:*
  - (a) IVOL quintiles; short daily-hedged call; Q5−Q1 > 0.
  - (b) Fama-MacBeth slope on IVOL for the long to-maturity return < 0.
- *Prediction:* Q5−Q1 about 1.4% EW and about half that VW. Slope about −0.04.
- *Rule:* replicated if both (a) and (b) have the right sign with |t| ≥ 1.96.

**H3. Ten characteristics predict returns to writing delta-hedged calls** (Zhan Table 3).
- *Characteristics:*
  - Higher writer returns for high CFV, CH, DISP, ISSUE_1Y, ISSUE_5Y, TEF.
  - Higher writer returns for low PM, ln(PRICE), PROFIT, ZS.
- *Test:* Stock-VW 10−1 spread per characteristic, with Newey-West t. Also EW and Option-VW.
- *Multiple testing:* 10 signals, so each must pass BH-FDR at q = 0.05. We also report which pass t ≥ 3.0.
- *Rule:* each characteristic gets its own verdict. H3 as a whole is replicated if at least 8 of 10 pass FDR with the right sign.
- *Robustness, not separate verdicts:*
  - subperiods (Zhan Table 4);
  - dependent double sorts on IVOL, Amihud, VOL_DEV, size (Table 5);
  - costs at 0, 25, 50, 75 and 100% of the quoted spread (Table 6);
  - puts (Appendix A4).

**H4. Stock factors do not explain the spreads, but two option factors do** (Zhan Tables 9 and 10).
- *Tests:* alphas of the 10 spread strategies against:
  - (a) FF5 + momentum;
  - (b) option IVOL factor + option illiquidity factor, each a 10−1 Stock-VW writer spread sorted on IVOL or Amihud.
- *Prediction:* the average |alpha| is about the raw spread under (a), and falls about 80% under (b), with at most 2 of the 10 alphas still significant.
- *Rule:* replicated if both hold.

**H4b. Economic channels explain part of the predictability** (Zhan Section 3).
- *Test:* average shrink in the Fama-MacBeth characteristic slopes after adding VRP, MAX5 and VOLVOL.
- *Prediction:* each shrinks the slopes by 25-35% (VRP 26%, lottery 34%). Together they leave the slopes significant.
- We do **not** have PIN, TAQ intraday VRP or OPRA spreads. Our proxies are noted in section 4.

### Our own hypotheses

**H5. Predictability decays after it becomes public** (McLean and Pontiff 2016: stock anomalies lose about 26% out of sample and about 58% after publication).
- *Test:* for each strategy, regress the monthly return on a constant + PostSample + PostPublication dummies.
  - Strategies: Cao-Han IVOL 5−1, each Zhan 10−1, and the equal-weight average of Zhan's 10.
  - Breakpoints: Cao-Han sample end Oct 2009 and SSRN posting Mar 2011; Zhan sample end Apr 2016 and publication Jun 2021.
- *Prediction:* negative coefficients, but spreads stay positive. Limits to arbitrage in options are larger than in stocks, so decay should be smaller than McLean-Pontiff's.
- *Rule:*
  - **Supported** if the average-of-10 PostSample coefficient is negative with t ≤ −1.96, **or** at least 7 of the 10 strategies have negative PostSample coefficients (sign test p < 0.05 needs 9 of 10; 7 of 10 is reported as directional).
  - **Not supported** if the post-sample average spread is at least the in-sample average.
- *Power:* we report the minimum detectable decline (2.8 × SE). Post-publication Zhan has only about 40 months, so that comparison is low-power by construction and we say so.

**H6. Combining signals beats single signals out of sample, net of costs.**
- *Test:* expanding-window predictions for writer returns, refit every January.
  - Features: all 22 characteristics, rank-standardized each month.
  - Models: OLS, ridge, LASSO, plus an equal-weight composite using Zhan's ex-ante signs.
  - First test year 2004. The ridge/LASSO penalty is chosen on the last 36 training months only.
- *Metrics:*
  - monthly rank IC (Spearman) with Newey-West t;
  - cross-sectional OOS R²;
  - 10−1 spread gross and net at 50% effective spread;
  - Sharpe and turnover.
- *Prediction:* ridge and the composite beat the median single signal on Sharpe. Net-of-cost spread stays positive.
- *Rule:*
  - **Supported** if the best pre-specified combiner (ridge) has a higher OOS Sharpe than the median single-signal strategy and a positive net spread with t ≥ 1.96.
  - **Partially supported** if only gross holds.
- The equal-weight composite is a true out-of-sample test only after Apr 2016, because its signs come from Zhan's in-sample results. We report that window separately.

**H7. Predictability is concentrated in small and illiquid stocks** (Cao-Han: the IVOL spread is 1.63% in the smallest size quintile vs 0.32% in the largest).
- *Test:* dependent double sort, size terciles then signal quintiles, for IVOL and the ridge combiner. Plus the same sort restricted to the 50 largest stocks.
- *Rule:* **Supported** if the small-tercile 5−1 exceeds the large-tercile 5−1 with a difference t ≥ 1.96.
- *Why it matters:* our first-pass model used 10 mega-caps. If H7 holds, that design was looking where the effect is weakest.

## 4. Experiment

**Data (WRDS):**
- OptionMetrics `opprcd` (prices), `secprd`, `distrd`
- CRSP daily stock file and names
- Compustat `funda` with the CCM link
- I/B/E/S summary EPS
- WRDS links OptionMetrics-CRSP and IBES-CRSP
- Fama-French daily and monthly factors

Sample: Jan 1996 to Dec 2024.

**Option selection (each month-end):**
- In SQL: one call and one put per stock, shortest standard maturity over 30 days, closest to ATM.
- Then, in order, each step's attrition logged:
  1. link to CRSP;
  2. share codes 10/11;
  3. price ≥ $5;
  4. no ex-dividend before expiry;
  5. volume > 0, bid > 0, bid < ask, mid ≥ $1/8;
  6. no-arbitrage bounds;
  7. S/K in [0.8, 1.2];
  8. majority maturity for that month;
  9. both call and put available.

**Returns (per option, from daily paths):**
- Black-Scholes delta from the option's own implied vol. IV is carried forward on days it is missing.
- An option with a zero bid is marked at ask/2 rather than dropped. Dropping it would condition on future quote availability and remove large-move paths.
- Exit at the next month-end close. If that quote is missing, use the last quote up to 5 trading days old, else missing (rate reported).
- To maturity, the exit value is intrinsic value at the last close.
- Windows with a split or option-contract adjustment (cfadj changes) are dropped and counted.

**Characteristics (permno-month, known at month-end t):**
- From CRSP daily:
  - IVOL: FF3 residuals, daily, month t, annualized
  - Amihud
  - MAX5
  - RV12 and RV1
  - RET_1 and RET_12_2
  - ISSUE_1Y and ISSUE_5Y (split-adjusted shares)
  - size and price
- From Compustat (usable 6 months after fiscal year end): CH, PM, PROFIT, TEF, ZS, BM, CFV
- From I/B/E/S: DISP
- From options:
  - VOL_DEV = ln(RV12/IV_ATM)
  - VRP = IV_ATM² − RV1² (daily-data proxy for Zhan's intraday measure)
  - VOLVOL (dispersion of the held option's IV over the prior month)
  - quoted relative spread
  - vega/S

**Out-of-sample discipline:** no test-period data is used for any choice of filter, penalty or sign. The only exception is that H6's equal-weight composite uses the paper's signs, which is flagged in H6.

## 5. Is the procedure working? (gates before any hypothesis is tested)

`step3_procedure_checks.py` must PASS before `step4` runs.

1. **Engine in a known world.** Simulate GBM where implied vol equals true vol. The mean daily-hedged gain must be about 0 (|t| < 2). With implied vol above true vol, the writer must earn a positive return. This checks the accounting, not the data.
2. **Planted-truth recovery.** On synthetic data with a planted IVOL and CH premium and eight null characteristics:
   - IVOL and CH must come out significant;
   - at most two null characteristics may pass FDR.
3. **Data sanity:**
   - mean moneyness about 1.00;
   - days to maturity concentrated in 47-52;
   - stale-exit rate < 5%;
   - OptionMetrics delta vs our BS delta correlation > 0.95;
   - attrition table printed.
4. **Replication gates** (real data only):
   - Cao-Han mean long call in [−1.2%, −0.5%];
   - Zhan mean writer return in [2.5%, 4.5%];
   - option-month count within 25% of 186,220 over Zhan's window.

**If any gate fails:** troubleshoot (filters, units, cfadj, delta sign, horizon alignment, look-ahead), fix, and re-run. Do not proceed. Each failure and fix is logged in section 8.

## 6. Analysis and conclusions

`step4_test_hypotheses.py` produces one table per hypothesis in `output/tables`. `step5_communicate.py` assigns verdicts mechanically using the rules in section 3 and writes `output/RESULTS.md`.

Results that do not align with a hypothesis are reported as such, and become new questions (section 7).

## 7. Communicating (30-minute presentation, 5 speakers)

1. Question, why delta-hedged, intuition (4 min)
2. Experiment: data, filters, how one delta-hedged return is built, the procedure gates (6 min)
3. Replication: H1-H4 next to the papers' numbers (7 min)
4. Our questions: H5 decay, H6 combination, H7 size (7 min)
5. Costs, limitations, what's left unexplained, future questions (4 min), then Q&A

## 8. Deviation log

| Date | Change | Reason |
|---|---|---|
| 2026-12-01 | H2, H5, H7 use the writer's daily-hedged return = −(Eq. 1 gain)/\|Δ0·S0 − C0\|. Table 8's compounded H_{n+1}/H_n is reported winsorized (0.5/99.5% per month) as robustness. | Found in the synthetic procedure check, before any real data: compounding explodes when H = ΔS − C nears zero (deep OTM calls), e.g. a 2,337% one-month "return". Eq. 1 is Cao-Han's own regression variable. |
| 2026-12-01 | Liquidity filters (volume, bid, spread, mid, moneyness) now applied **before** picking the closest-to-ATM contract, in SQL. | First real run failed the replication gate: only about 330 stocks/month against Zhan's 763 and Cao-Han's 1,514. Picking first and filtering after drops a stock whenever its single closest contract didn't trade that day. `diag_selection.py` tested this on four dates before re-pulling. Result: filter-then-select keeps 2.0-2.2x as many stocks with a usable call and put (1998: 250 vs 544; 2005: 553 vs 938; 2012: 666 vs 1,356; 2019: 773 vs 1,630), and the picked options stay near the money (median distance from at-the-money 2-4%). Hypothesis confirmed. |
| 2026-12-01 | Each paper is replicated on its own sample. Cao-Han (H1 long DH, H2, H5 IVOL strategy, H7): no $5 price filter, calls not required to have a matching put. Zhan (H1 writer BH, H3, H4, H5 Zhan strategies, H6): price >= $5 and both a call and a put. | Cao-Han's text lists no price or pairing filter. Both filters drop cheap and illiquid stocks, which is where both papers find the premium, so applying them to Cao-Han biases its average toward zero. |
| 2026-12-01 | **Finding: the published levels need information from the exit date.** Every analysis now runs twice. The *implementable* sample (headline) uses nothing after entry. The *as-published* sample also drops options that fail each paper's own filters at month-end t+1. Gate D is evaluated on the as-published sample with the original bands; implementable values are reported as INFO. | `diag_returns.py` on real data. Unconditioned, our Cao-Han distribution matches the paper below the median (p10 −6.00 vs −5.47, p25 −2.90 vs −2.86) but has a fatter right tail (p90 5.75 vs 3.76). Our Zhan distribution has a fatter left tail (p10 −8.27 vs −1.45). Requiring exit S/K in [0.8, 1.2] and a valid exit quote moves Zhan from 0.55% to 3.12% (paper 3.50%), sd from 9.9 to 5.4 (paper 5.65), p90 to 8.85 (9.12). It moves Cao-Han from −0.19% to −1.27% (paper −0.81%), p90 to 3.33 (3.76). The direction and size were predicted before the test. Dropping big-move paths removes long-gamma wins and short-gamma losses, which inflates both papers' premiums. |
| 2026-12-01 (after first full results) | H4 verdict reads "not testable" when at most 2 raw spreads are significant. Added two tables, labeled exploratory: H3 with daily-hedged writer returns, and H3h on the mechanism of the exit-date selection. | The H4 rule as written gave "partially replicated" when there was nothing to explain (implementable raw average 0.22%), which is meaningless. The two tables test the explanation for the main finding (characteristic spreads vanish without exit information). They were added after seeing results, so they're reported as exploratory, not confirmatory. |
| 2026-12-01 | H3 cost table also reports costs netted across legs. | A long-short pays the spread on both legs; Zhan's Table 6 magnitudes look closer to netting. We report both and use both-legs as the headline. |
| 2026-12-01 (after first full results) | H6 adds elastic net (L1+L2, alpha and mix chosen on the same 36-month validation window) and gradient-boosted trees (nonlinear; 3 settings chosen the same way). Also adds table H6c: each model refit once on all months and scored on the same 2004-2024 months, next to its walk-forward score. All three are exploratory; the H6 verdict still uses ridge. | The project proposal promised elastic net, and a nonlinear model answers "why only linear?". H6c measures how much of a model's fit disappears when it has not seen the months it is scored on (overfitting). Added after seeing results, so not confirmatory. |
