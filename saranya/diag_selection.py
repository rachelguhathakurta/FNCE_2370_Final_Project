"""Troubleshooting test for the failed replication gate (a few minutes).

Hypothesis: our sample is ~3x smaller than the papers' because we pick the single closest-to-ATM
contract FIRST and apply the liquidity filters AFTER. If that one contract did not trade that day,
the stock is lost, even when the next strike did trade. Picking the closest-to-ATM contract among
those that pass the filters should keep far more stocks.

    python diag_selection.py --user anantsar
"""

import argparse

import pandas as pd

DATES = ["1998-06-30", "2005-06-30", "2012-06-29", "2019-06-28"]

BASE = """
with s as (select secid, abs(close) as spot from optionm.secprd where date = '{d}' and close <> 0),
o as (
  select o.secid, o.cp_flag, o.exdate, o.strike_price / 1000.0 as strike, o.volume,
         o.best_bid, o.best_offer, (o.best_bid + o.best_offer) / 2 as mid, s.spot
  from optionm.opprcd{y} o join s on o.secid = s.secid
  where o.date = '{d}' and o.exdate - o.date > 30 and o.exdate - o.date <= 120
    and o.ss_flag = '0' and (o.expiry_indicator is null or o.expiry_indicator = '') {extra}
)
select distinct on (secid, cp_flag) * from o
order by secid, cp_flag, exdate, abs(strike / spot - 1)
"""
LIQUID = ("and o.volume > 0 and o.best_bid > 0 and o.best_bid < o.best_offer "
          "and (o.best_bid + o.best_offer) / 2 >= 0.125")


def passes(df):
    return (df.volume > 0) & (df.best_bid > 0) & (df.best_bid < df.best_offer) & (df.mid >= 0.125)


def both(df):
    return int((df.groupby("secid").cp_flag.nunique() == 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    import wrds
    db = wrds.Connection(wrds_username=ap.parse_args().user)
    rows = []
    for d in DATES:
        y = d[:4]
        a = db.raw_sql(BASE.format(d=d, y=y, extra=""))
        a = a[passes(a)]
        b = db.raw_sql(BASE.format(d=d, y=y, extra=LIQUID))
        b = b[(b.spot / b.strike).between(0.8, 1.2)]
        rows.append({"date": d, "A: select then filter (now)": both(a),
                     "B: filter then select": both(b),
                     "B: median |S/K - 1|": round((b.spot / b.strike - 1).abs().median(), 4)})
        print(rows[-1], flush=True)
    print("\nStocks with a usable call AND put on that month-end:\n", pd.DataFrame(rows).to_string(index=False))
    print("\nPapers for comparison: Zhan ~763 stocks/month (1996-2016), Cao-Han ~1,514 (1996-2009, calls).")


if __name__ == "__main__":
    main()
