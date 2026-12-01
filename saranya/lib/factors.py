"""Monthly stock factors (FF5 + momentum), aligned to the holding month."""

import numpy as np
import pandas as pd

import config as C
from lib.options import read


def _french_csv(name, cols):
    f = C.RAW / name
    if not f.exists():
        return None
    lines = f.read_text().splitlines()
    rows = []
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= len(cols) + 1 and parts[0].isdigit() and len(parts[0]) == 6:
            rows.append(parts[: len(cols) + 1])
        elif rows and not (parts[0].isdigit() and len(parts[0]) == 6):
            break   # monthly block ends where the annual block starts
    df = pd.DataFrame(rows, columns=["yyyymm"] + cols)
    df["ym"] = pd.PeriodIndex(df.yyyymm, freq="M")
    for c in cols:
        df[c] = pd.to_numeric(df[c]) / 100
    return df.drop(columns="yyyymm")


def monthly_factors():
    """DataFrame indexed by Period month with mktrf, smb, hml, rmw, cma, umd, rf (decimals)."""
    m = read("ff_monthly")
    m["ym"] = m.date.dt.to_period("M")
    m = m.drop(columns="date").set_index("ym")
    if "rmw" not in m or m.rmw.isna().all():
        f5 = _french_csv("F-F_Research_Data_5_Factors_2x3.csv", ["mktrf", "smb", "hml", "rmw", "cma", "rf"])
        if f5 is not None:
            m = m.drop(columns=[c for c in ["rmw", "cma"] if c in m]).join(
                f5.set_index("ym")[["rmw", "cma"]], how="left")
    return m


NBER_RECESSIONS = [("2001-03", "2001-11"), ("2007-12", "2009-06"), ("2020-02", "2020-04")]


def recession(periods):
    p = pd.PeriodIndex(periods, freq="M")
    out = np.zeros(len(p), dtype=bool)
    for a, b in NBER_RECESSIONS:
        out |= (p >= pd.Period(a, "M")) & (p <= pd.Period(b, "M"))
    return out
