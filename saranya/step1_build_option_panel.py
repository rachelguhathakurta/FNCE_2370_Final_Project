"""STEP 1 (experiment, part 1): build the option-month panel and its delta-hedged returns.

Output
  data/work_<tag>/option_panel.parquet   one row per stock x month-end x {C, P}
  output_<tag>/tables/attrition.csv      options/stocks surviving each filter, per year
"""

import time

import numpy as np
import pandas as pd

import config as C
from lib import options as O


def main():
    t0 = time.time()
    static = O.Static()
    panels, attr = [], []
    for year in O.years_available():
        dsf = O.read(f"crsp_dsf_{year}", columns=["permno", "date", "prc"])
        if dsf is None:
            print(f"{year}: no CRSP daily file, skipped")
            continue
        prices = dsf.assign(crsp_prc=dsf.prc.abs()).drop(columns="prc").drop_duplicates(["permno", "date"])
        sample, att = O.build_sample(year, static, prices)
        panel = O.returns(sample, year, static)
        panels.append(panel)
        attr.append(att)
        calls = panel[panel.cp_flag == "C"]
        z = calls[calls.zhan_ok]
        print(f"{year}: Cao-Han sample {len(calls):,} calls, mean long DH {calls.l_dh_m.mean():+.4f} | "
              f"Zhan sample {len(z):,} calls, mean writer BH {z.w_bh_m.mean():+.4f} | {time.time() - t0:.0f}s",
              flush=True)
    panel = pd.concat(panels, ignore_index=True)
    panel["spread_rel"] = (panel.best_offer - panel.best_bid) / panel.mid
    panel["vega_s"] = panel.vega / panel.spot
    mult = panel.contract_size if "contract_size" in panel else 100
    panel["oi_value"] = panel.open_interest * panel.mid * mult
    panel.to_parquet(C.WORK / "option_panel.parquet", index=False)

    att = pd.concat(attr)
    total = att.groupby("step", sort=False)[["options", "calls"]].sum()
    total["share_of_selected"] = total.options / total.options.iloc[0]
    att.to_csv(C.TABLES / "attrition_by_year.csv", index=False)
    total.to_csv(C.TABLES / "attrition.csv")
    print("\nAttrition (all years)\n", total.to_string())
    drops = panel.groupby("cp_flag")[["w_bh_m", "l_dh_m", "w_bh_x"]].apply(lambda x: x.isna().mean())
    print("\nShare of options with missing returns\n", drops.round(4).to_string())
    print(f"saved {len(panel):,} rows, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
