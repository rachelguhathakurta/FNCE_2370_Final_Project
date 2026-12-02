"""Single source of truth for paths, sample windows, filters and replication targets.

Every number a step relies on lives here so the design doc and the code cannot drift apart.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# RUN_TAG=real (default) reads data/raw; RUN_TAG=synth reads data/raw_synth (planted-truth test).
TAG = os.environ.get("RUN_TAG", "real")
SYNTHETIC = TAG != "real"
RAW = ROOT / "data" / ("raw" if TAG == "real" else f"raw_{TAG}")
WORK = ROOT / "data" / f"work_{TAG}"      # step1/step2 outputs
# SAMPLE_MODE=implementable (default, headline): no information from after the entry date.
# SAMPLE_MODE=paper: also drop options that fail each paper's own filters at the EXIT date,
# which is what reproduces the published numbers (see docs/RESEARCH_DESIGN.md, deviation log).
SAMPLE_MODE = os.environ.get("SAMPLE_MODE", "implementable")
CHECKS_FILE = ROOT / f"output_{TAG}" / "tables" / "procedure_checks.csv"
OUT = ROOT / (f"output_{TAG}" if SAMPLE_MODE == "implementable" else f"output_{TAG}_as_published")
TABLES = OUT / "tables"
FIGS = OUT / "figures"
for _d in (WORK, TABLES, FIGS):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- sample windows
SAMPLE_START = "1996-01-01"
SAMPLE_END = "2024-12-31"          # legacy CRSP daily file ends Dec 2024

CH_START, CH_END = "1996-01-31", "2009-10-31"        # Cao & Han (2013) sample
CH_PUBLIC = "2011-03-31"                             # SSRN posting (abstract 1786607)
ZHAN_START, ZHAN_END = "1996-01-31", "2016-04-30"    # Zhan, Han, Cao & Tong (2022)
ZHAN_PUBLIC = "2021-06-08"                           # RFS online publication

# ---------------------------------------------------------------- option selection
MIN_DTE = 30            # "more than 1 month to expiration"
MAX_DTE = 120           # SQL candidate window; majority-maturity filter tightens it
MONEYNESS = (0.8, 1.2)  # S/K
MIN_MID = 0.125         # midpoint at least $1/8
MIN_STOCK_PRICE = 5.0
SHARE_CODES = (10, 11)
EXIT_STALE_DAYS = 5     # accept an exit quote up to 5 trading days old, else missing

# ---------------------------------------------------------------- characteristics
COMPUSTAT_LAG_MONTHS = 6        # annual statements usable 6 months after fiscal year end
WINSOR = (0.005, 0.995)         # cross-sectional winsorization each month
MIN_IVOL_OBS = 15               # daily obs needed in a month for IVOL
MIN_STOCKS_PER_MONTH = 50       # skip sorts in thinner months

# Zhan et al. predictors. sign = +1 if HIGH value -> HIGH return to writing delta-hedged calls.
# The paper sorts on -PM, -ln(PRICE), -PROFIT, -ZS so decile 10 always has the higher return.
ZHAN_CHARS = {
    "CFV": +1, "CH": +1, "DISP": +1, "ISSUE_1Y": +1, "ISSUE_5Y": +1, "TEF": +1,
    "PM": -1, "LN_PRICE": -1, "PROFIT": -1, "ZS": -1,
}
CONTROL_CHARS = ["IVOL", "LN_AMIHUD", "VOL_DEV", "LN_ME", "LN_BM", "RET_1", "RET_12_2"]
EXPLAIN_CHARS = ["VRP", "MAX5", "VOLVOL"]   # Zhan Section 3 channels we can build from WRDS
OPTION_CHARS = ["SPREAD_REL", "VEGA_S", "IV_ATM"]

# ---------------------------------------------------------------- statistics
NW_LAGS = None            # None -> floor(4 (T/100)^(2/9))
T_HURDLE = 3.0            # Harvey, Liu & Zhu (2016) multiple-testing hurdle
FDR_Q = 0.05
COST_FRACTIONS = [0.0, 0.25, 0.5, 0.75, 1.0]   # effective / quoted spread (Zhan Table 6)
BASE_COST = 0.5                                 # headline net-of-cost assumption
STOCK_COST = 0.0005     # half-spread per $ of stock traded for the delta hedge (5 bp), always charged in net

# ---------------------------------------------------------------- ML combination (H6)
ML_FIRST_OOS_YEAR = 2004
ML_VALID_MONTHS = 36
RIDGE_ALPHAS = [10.0 ** p for p in range(0, 8)]
LASSO_ALPHAS = [10.0 ** p for p in range(-7, -1)]
ENET_L1_RATIOS = [0.2, 0.5, 0.8]                 # elastic net mixes: 0 = ridge-like, 1 = LASSO
# Gradient-boosted trees (nonlinear benchmark). Small grid, chosen on the same validation window.
GBRT_GRID = [{"max_leaf_nodes": 7, "learning_rate": 0.05},
             {"max_leaf_nodes": 15, "learning_rate": 0.05},
             {"max_leaf_nodes": 31, "learning_rate": 0.03}]
GBRT_FIXED = {"max_iter": 200, "min_samples_leaf": 500, "l2_regularization": 1.0,
              "early_stopping": False, "random_state": 0}

# ---------------------------------------------------------------- replication targets
# Values copied from the papers. se = estimate / reported t-stat where a t-stat is given.
TARGETS = {
    # Cao & Han (2013) Table 1: long daily-rebalanced delta-hedged ATM call, scaled by (Delta S - C)
    "ch_long_dh_call_month_mean": -0.0081,
    "ch_long_dh_call_maturity_mean": -0.0113,
    # Cao & Han Table 8: short delta-hedged calls, IVOL quintile 5-1, equal weight (text: 1.4%)
    "ch_ivol_q5_q1_ew": 0.014,
    # Cao & Han Table 2 Panel B Model 1: FM coefficient on IVOL (to-maturity return)
    "ch_fm_ivol_coef": -0.0405, "ch_fm_ivol_t": -15.46,
    # Zhan et al. Table 1: writing delta-neutral calls, buy-and-hold
    "zhan_write_bh_month_mean": 0.0350, "zhan_write_bh_month_sd": 0.0565,
    "zhan_write_bh_maturity_mean": 0.0587,
    "zhan_n_option_months": 186_220,
}
# Zhan Table 3, Stock-VW (10-1) spread and Newey-West t, monthly, decimals
ZHAN_TABLE3_VW = {
    "CFV": (0.0087, 5.92), "CH": (0.0048, 2.02), "DISP": (0.0151, 10.94),
    "ISSUE_1Y": (0.0056, 4.86), "ISSUE_5Y": (0.0073, 7.98), "TEF": (0.0128, 8.88),
    "PM": (0.0192, 11.98), "LN_PRICE": (0.0467, 25.17), "PROFIT": (0.0173, 10.96),
    "ZS": (0.0185, 10.73),
}
ZHAN_TABLE3_EW = {
    "CFV": 0.0163, "CH": 0.0211, "DISP": 0.0203, "ISSUE_1Y": 0.0160, "ISSUE_5Y": 0.0186,
    "TEF": 0.0187, "PM": 0.0253, "LN_PRICE": 0.0501, "PROFIT": 0.0248, "ZS": 0.0260,
}
# Zhan Table 10: average alpha of the 10 strategies
ZHAN_AVG_RAW, ZHAN_AVG_ALPHA_2F = 0.0156, 0.0034
