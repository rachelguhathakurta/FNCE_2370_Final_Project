# FNCE 2370: Option return predictability (Cao & Han 2013; Zhan, Han, Cao & Tong 2022)

The code is organized around the scientific method. Each step is one script, and nothing downstream runs until the procedure gate passes.

| Method step | File | What it does |
|---|---|---|
| Ask a question, background research, construct hypotheses | `docs/RESEARCH_DESIGN.md` | Question, what the two papers do, hypotheses H1 to H7 with tests and verdict rules, fixed before any results. Section 8 is the deviation log. |
| Test with an experiment | `step0_extract_wrds.py`, `step1_build_option_panel.py`, `step2_build_characteristics.py` | Pull WRDS data, select one call and one put per stock-month, apply the papers' filters (with attrition logged), compute delta-hedged returns, build characteristics. |
| Procedure working? (troubleshoot loop) | `step0_make_synthetic.py`, `step3_procedure_checks.py` | Simulated Black-Scholes worlds run through the real return code; synthetic data with planted effects; data sanity checks; replication gates. Any FAIL stops the pipeline. |
| Analyze data and draw conclusions | `step4_test_hypotheses.py` | One table per hypothesis, with Newey-West inference, FDR, factor alphas, an out-of-sample ML combination, and a decay test. |
| Communicate results | `step5_communicate.py`, `step6_figures.py` | `step5` assigns verdicts with the pre-set rules and writes `RESULTS.md`. `step6` draws about 24 slide-ready charts comparing the tradable sample, the as-published sample and the papers, into `output_real/deck_figures/` (`all_figures.pdf` to browse). Colors are consistent across charts: blue = tradable, orange = as-published, gray = paper. |

Shared settings (sample windows, filters, paper targets) live in `config.py`. Library code is in `lib/`:
- `options.py`: filters and the return engine
- `chars.py`: characteristics
- `stats.py`: Newey-West, Fama-MacBeth, sorts, FDR
- `factors.py`: stock factors
- `bs.py`: Black-Scholes

## Run it

```bash
pip install -r requirements.txt

# 1. Procedure check on synthetic data (about 1 minute, no WRDS needed)
python run_all.py --synthetic          # -> output_synth/RESULTS.md

# 2. Real data
python step0_extract_wrds.py --user YOUR_WRDS_ID --check   # confirms tables/columns exist
python step0_extract_wrds.py --user YOUR_WRDS_ID           # pulls into data/raw (resumable)
python run_all.py                                          # -> output_real/RESULTS.md
```

Diagnostics (troubleshooting loop, no WRDS, under a minute each): `diag_selection.py` (contract selection),
`diag_returns.py` (return distributions vs the papers, exit-date test), `diag_exit_reasons.py` (why options fail
the filters at exit, tail mass, raw vs winsorized spreads).

If WRDS has no five-factor table, download `F-F_Research_Data_5_Factors_2x3.csv` from Ken French's data library into `data/raw/`.

## Return definitions

All returns are decimals per holding period. Positions are entered at month-end t.

| Column | Meaning | Source |
|---|---|---|
| `w_bh_m` | Writer of the delta-neutral option, buy-and-hold to month-end t+1: (W1 − W0)/\|W0\|, W = Δ0·S − O | Zhan |
| `w_bh_x` | Same, held to expiry (exit value = intrinsic value) | Zhan |
| `l_dh_m` | Long option with the delta re-hedged daily and financing at the risk-free rate (Eq. 1), divided by \|Δ0·S0 − O0\| | Cao-Han |
| `l_dh_x` | Same, held to expiry | Cao-Han |
| `w_dh_m` | −`l_dh_m`, the writer's side; headline for H2, H5 and H7 | |
| `w_dhc_m` | Cao-Han Table 8 compounded H_{n+1}/H_n; only used winsorized, see deviation log | Cao-Han |
| `cu_bh_*` | Quoted half-spreads paid at entry and exit ÷ \|W0\|. Net return = gross − k·cu − sc, with k = effective ÷ quoted spread | |
| `sc_bh_*`, `sc_dh_m` | Stock trading cost of the delta hedge (5 bp per $ traded, `config.STOCK_COST`) ÷ \|W0\|: entry and exit only for buy-and-hold, every daily re-hedge for `dh` | |

Delta is Black-Scholes delta from the option's own implied vol, which is what Cao-Han use. A zero bid is marked at ask/2 rather than dropped; dropping it would remove large-move paths because the filter looks into the future.
