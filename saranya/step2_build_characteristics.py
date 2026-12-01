"""STEP 2 (experiment, part 2): stock and option characteristics known at each month-end,
merged onto the option panel.

Output
  data/work_<tag>/analysis_panel.parquet   option panel + all characteristics
  output_<tag>/tables/char_coverage.csv     share of option-months with each characteristic
"""

import time

import numpy as np
import pandas as pd

import config as C
from lib import chars


ALL_CHARS = list(C.ZHAN_CHARS) + C.CONTROL_CHARS + C.EXPLAIN_CHARS + C.OPTION_CHARS


def main():
    t0 = time.time()
    print("CRSP daily measures")
    daily = chars.daily_measures()
    print("CRSP monthly measures")
    m = chars.monthly_measures().merge(daily, on=["permno", "ym"], how="left")
    print("Compustat")
    m = chars.compustat(m)
    print("IBES")
    m = chars.ibes(m)
    m["LN_AMIHUD"] = np.log(m.AMIHUD.where(m.AMIHUD > 0))

    panel = pd.read_parquet(C.WORK / "option_panel.parquet")
    panel["ym"] = panel.date.dt.to_period("M")
    panel["mi"] = chars.month_index(panel.ym)

    # option-implied stock-level variables (call and put of the same stock-month)
    wide = panel.pivot_table(index=["secid", "mi"], columns="cp_flag",
                             values=["impl_volatility", "spread_rel", "vega_s", "volvol_path"])
    opt = pd.DataFrame(index=wide.index)
    opt["IV_ATM"] = wide["impl_volatility"].mean(axis=1)
    opt["SPREAD_REL"] = wide["spread_rel"]["C"]
    opt["VEGA_S"] = wide["vega_s"]["C"]
    vv = wide["volvol_path"].mean(axis=1).rename("VOLVOL").reset_index()
    vv["mi"] = vv.mi + 1            # IV path over (t-1, t] is known at t
    opt = opt.reset_index().merge(vv, on=["secid", "mi"], how="left")

    m = m.drop(columns=["date"]).rename(columns={"mi": "mi_m"})
    df = panel.merge(opt, on=["secid", "mi"], how="left")
    df = df.merge(m.drop(columns=["mi_m"]), on=["permno", "ym"], how="left")
    df["VOL_DEV"] = np.log(df.RV12 / df.IV_ATM)
    df["VRP"] = df.IV_ATM ** 2 - df.RV1 ** 2
    df["ym"] = df.ym.astype(str)
    df.to_parquet(C.WORK / "analysis_panel.parquet", index=False)

    calls = df[df.cp_flag == "C"]
    cov = calls.groupby(calls.date.dt.year)[ALL_CHARS].apply(lambda x: x.notna().mean()).round(3)
    cov.to_csv(C.TABLES / "char_coverage.csv")
    print("\nCoverage of characteristics among call-months (share non-missing), by year")
    print(cov.T.to_string())
    print(f"saved {len(df):,} rows, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
