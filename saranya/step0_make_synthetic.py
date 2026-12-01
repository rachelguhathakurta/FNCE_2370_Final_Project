"""STEP 0 (alternative): build a synthetic raw dataset with KNOWN truth, in exactly the schema
step0_extract_wrds.py writes. Used for the "procedure working?" gate: the pipeline must
recover effects we planted and must not invent effects we did not plant.

Planted truth (the only sources of predictable writer returns):
  * implied vol = expected true vol x (1 + 0.03 + 0.12 z_IVOL + 0.06 z_CH)
    -> writing delta-hedged options earns more on high-IVOL and high-cash stocks.
  * every other characteristic (CFV, DISP, ISSUE, TEF, PM, PRICE, PROFIT, ZS, ...) is noise.
Also planted so filters get exercised: dividend payers, sub-$5 stocks, non-common share codes,
zero-volume and zero-bid quotes, off-cycle expiries, missing path days, a few stock splits.

    python step0_make_synthetic.py --out data/raw_synth --stocks 400
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lib import bs

ROOT = Path(__file__).resolve().parent


def third_friday(year, month):
    first = pd.Timestamp(year=year, month=month, day=1)
    offset = (4 - first.weekday()) % 7
    return first + pd.Timedelta(days=offset + 14)


def expiry_after(date, min_days=30, months_ahead=0):
    d = pd.Timestamp(date)
    for k in range(0, 6):
        y, m = (d.year * 12 + d.month - 1 + k) // 12, (d.year * 12 + d.month - 1 + k) % 12 + 1
        ex = third_friday(y, m)
        ex = ex + pd.Timedelta(days=1) if ex.year < 2015 else ex   # pre-2015 Saturday convention
        if (ex - d).days > min_days:
            if months_ahead == 0:
                return ex
            months_ahead -= 1
    raise ValueError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "raw_synth"))
    ap.add_argument("--stocks", type=int, default=400)
    ap.add_argument("--start", type=int, default=1998)
    ap.add_argument("--end", type=int, default=2010)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    N = a.stocks

    days = pd.bdate_range(f"{a.start - 5}-01-01", f"{a.end + 1}-06-30")
    D = len(days)
    month = days.to_period("M")
    m_codes, months = pd.factorize(month)
    M = len(months)

    # ------------------------------------------------------------ factors
    mkt = rng.normal(0.0003, 0.011, D)
    smb = rng.normal(0.0001, 0.005, D)
    hml = rng.normal(0.0001, 0.005, D)
    rf = np.full(D, 0.0001)
    umd = rng.normal(0.0003, 0.007, D)
    ffd = pd.DataFrame({"date": days, "mktrf": mkt, "smb": smb, "hml": hml, "rf": rf, "umd": umd})
    ffd[ffd.date.dt.year >= a.start].to_parquet(out / "ff_daily.parquet", index=False)
    g = ffd.groupby(month)
    ffm = pd.DataFrame({
        "date": g.date.max().values,
        **{c: g[c].apply(lambda x: np.prod(1 + x) - 1).values for c in ["mktrf", "smb", "hml", "rf", "umd"]},
    })
    ffm["rmw"] = rng.normal(0.003, 0.02, len(ffm))
    ffm["cma"] = rng.normal(0.003, 0.02, len(ffm))
    ffm.to_parquet(out / "ff_monthly.parquet", index=False)

    # ------------------------------------------------------------ stocks
    beta = rng.uniform(0.5, 1.5, N)
    b_smb, b_hml = rng.normal(0, 0.5, N), rng.normal(0, 0.5, N)
    base_ivol = np.exp(rng.normal(np.log(0.30), 0.45, N))        # annual idio vol level
    log_iv = np.log(base_ivol)[None, :] + np.zeros((M, 1))
    for t in range(1, M):                                          # AR(1) monthly idio-vol regime
        log_iv[t] = np.log(base_ivol) + 0.8 * (log_iv[t - 1] - np.log(base_ivol)) + rng.normal(0, 0.15, N)
    idio_ann = np.exp(log_iv)                                      # (M, N)
    eps = rng.standard_normal((D, N)) * idio_ann[m_codes] / np.sqrt(252)
    ret = beta * mkt[:, None] + b_smb * smb[:, None] + b_hml * hml[:, None] + eps
    ret = np.clip(ret, -0.6, 1.0)
    p0 = np.exp(rng.uniform(np.log(4), np.log(150), N))
    price = p0 * np.cumprod(1 + ret, axis=0)
    shrout = np.exp(rng.uniform(np.log(5e3), np.log(5e6), N))      # thousands
    # share issuance: random walk with occasional issues/buybacks (noise, varies over time)
    jumps = rng.normal(0, 0.01, (M, N)) + np.where(rng.random((M, N)) < 0.02, rng.normal(0, 0.15, (M, N)), 0)
    shares = shrout * np.exp(np.cumsum(jumps, axis=0))[m_codes]
    vol_sh = (rng.lognormal(0, 0.5, (D, N)) * shares * 1000 * 0.004).astype(np.int64)

    # splits for 3 stocks: price halves, shares double; CRSP cfacshr = 2 before, 1 after
    cfacshr = np.ones((D, N))
    split_day = {}
    for i in rng.choice(N, 3, replace=False):
        d = rng.integers(D // 3, 2 * D // 3)
        split_day[i] = d
        price[d:, i] /= 2
        shares[d:, i] *= 2
        cfacshr[:d, i] = 2.0
    secid = 100000 + np.arange(N)
    permno = 10000 + np.arange(N)
    shrcd = np.where(rng.random(N) < 0.05, 73, 11)
    divpayer = rng.random(N) < 0.30
    ch_level = rng.beta(2, 6, N)                                   # cash / assets, persistent
    spread_k = rng.uniform(0.03, 0.15, N)                          # option relative half-spread

    # ------------------------------------------------------------ CRSP daily / monthly / names
    keep = days.year >= a.start - 1
    prc_signed = np.where(rng.random((D, N)) < 0.02, -price, price)
    dsf = pd.DataFrame({
        "permno": np.tile(permno, D), "date": np.repeat(days, N),
        "ret": ret.ravel(), "prc": prc_signed.ravel(), "vol": vol_sh.ravel(),
        "shrout": shares.ravel(), "cfacshr": cfacshr.ravel(),
    })
    # split day: CRSP return is the true return (price halving is not a loss)
    for i, d in split_day.items():
        dsf.loc[(dsf.permno == permno[i]) & (dsf.date == days[d]), "ret"] = ret[d, i]
    for y, part in dsf[np.repeat(keep, N)].groupby(dsf.date.dt.year):
        part.to_parquet(out / f"crsp_dsf_{y}.parquet", index=False)
    dsf["ym"] = dsf.date.dt.to_period("M")
    gm = dsf.groupby(["permno", "ym"])
    msf = gm.agg(date=("date", "max"), prc=("prc", "last"), shrout=("shrout", "last"),
                 cfacshr=("cfacshr", "last"), vol=("vol", "sum")).reset_index()
    msf["ret"] = gm.ret.apply(lambda x: np.prod(1 + x) - 1).values
    msf.drop(columns="ym").to_parquet(out / "crsp_msf.parquet", index=False)
    del dsf
    pd.DataFrame({"permno": permno, "namedt": pd.Timestamp("1980-01-01"),
                  "nameendt": pd.Timestamp("2099-12-31"), "shrcd": shrcd, "exchcd": 1}
                 ).to_parquet(out / "crsp_names.parquet", index=False)

    # ------------------------------------------------------------ links
    pd.DataFrame({"secid": secid, "permno": permno, "sdate": pd.Timestamp("1990-01-01"),
                  "edate": pd.Timestamp("2099-12-31"), "score": 1}
                 ).to_parquet(out / "om_crsp_link.parquet", index=False)
    gvkey = [f"{100000 + i:06d}" for i in range(N)]
    pd.DataFrame({"gvkey": gvkey, "permno": permno, "linkdt": pd.Timestamp("1980-01-01"),
                  "linkenddt": pd.NaT}).to_parquet(out / "ccm_link.parquet", index=False)
    tick = [f"T{i:04d}" for i in range(N)]
    pd.DataFrame({"ticker": tick, "permno": permno, "sdate": pd.Timestamp("1980-01-01"),
                  "edate": pd.Timestamp("2099-12-31"), "score": 1}
                 ).to_parquet(out / "ibes_link.parquet", index=False)

    # ------------------------------------------------------------ Compustat (noise except CH)
    rows = []
    for y in range(a.start - 10, a.end + 1):
        at = np.exp(rng.normal(7, 1.5, N))
        sale = at * rng.uniform(0.3, 1.5, N)
        rows.append(pd.DataFrame({
            "gvkey": gvkey, "datadate": pd.Timestamp(f"{y}-12-31"), "fyear": y, "at": at,
            "che": np.clip(ch_level + rng.normal(0, 0.03, N), 0.001, 0.95) * at,
            "ni": at * rng.normal(0.04, 0.08, N), "ib": at * rng.normal(0.04, 0.08, N),
            "dp": at * rng.uniform(0.01, 0.06, N), "revt": sale, "sale": sale,
            "oiadp": sale * rng.normal(0.1, 0.15, N), "ebit": sale * rng.normal(0.1, 0.15, N),
            "ceq": at * rng.uniform(0.2, 0.6, N), "seq": at * rng.uniform(0.2, 0.6, N),
            "txditc": at * 0.02, "pstk": 0.0, "pstkrv": 0.0, "pstkl": 0.0,
            "act": at * rng.uniform(0.2, 0.6, N), "lct": at * rng.uniform(0.1, 0.4, N),
            "re": at * rng.normal(0.2, 0.3, N), "lt": at * rng.uniform(0.3, 0.8, N),
            "sstk": at * rng.exponential(0.02, N), "prstkc": at * rng.exponential(0.01, N),
            "dv": at * rng.exponential(0.01, N), "dltis": at * rng.exponential(0.03, N),
            "dltr": at * rng.exponential(0.03, N), "dlcch": np.nan,
        }))
    pd.concat(rows).to_parquet(out / "comp_funda.parquet", index=False)

    # ------------------------------------------------------------ IBES (noise)
    rows = []
    for mth in months[(months.year >= a.start - 1) & (months.year <= a.end)]:
        statpers = mth.to_timestamp() + pd.Timedelta(days=14)
        meanest = rng.normal(2, 1, N)
        rows.append(pd.DataFrame({"ticker": tick, "statpers": statpers, "meanest": meanest,
                                  "stdev": np.abs(meanest) * rng.exponential(0.08, N),
                                  "numest": rng.integers(1, 20, N)}))
    pd.concat(rows).to_parquet(out / "ibes_statsum.parquet", index=False)

    # ------------------------------------------------------------ dividends
    rows = []
    for i in np.flatnonzero(divpayer):
        for d in days[(days.year >= a.start)][::63]:
            rows.append((secid[i], d + pd.Timedelta(days=int(rng.integers(0, 40))), 0.25, 1))
    pd.DataFrame(rows, columns=["secid", "ex_date", "amount", "distr_type"]
                 ).to_parquet(out / "om_distrd.parquet", index=False)

    # ------------------------------------------------------------ secprd
    secprd = pd.DataFrame({"secid": np.tile(secid, D), "date": np.repeat(days, N),
                           "close": price.ravel(), "cfadj": cfacshr.ravel()})
    secprd = secprd[secprd.date.dt.year >= a.start]
    for y, part in secprd.groupby(secprd.date.dt.year):
        part.to_parquet(out / f"om_secprd_{y}.parquet", index=False)

    # ------------------------------------------------------------ options
    date_idx = {d: k for k, d in enumerate(days)}
    month_end_idx = pd.Series(np.arange(D)).groupby(m_codes).max().values
    sys_ann = np.sqrt(beta ** 2 * (0.011 ** 2 * 252) + (b_smb ** 2 + b_hml ** 2) * (0.005 ** 2 * 252))
    oid = 1
    for y in range(a.start, a.end + 1):
        sel_rows, path_rows = [], []
        for t in np.flatnonzero(months.year == y):
            e = month_end_idx[t]
            d0 = days[e]
            # cross-sectional z-scores of the planted drivers (measured IVOL proxy and CH)
            z_iv = (log_iv[t] - log_iv[t].mean()) / log_iv[t].std()
            z_ch = (ch_level - ch_level.mean()) / ch_level.std()
            exp_vol = np.sqrt(sys_ann ** 2 + idio_ann[min(t + 1, M - 1)] ** 2)
            iv0 = exp_vol * (1 + 0.03 + 0.12 * z_iv + 0.06 * z_ch)
            iv0 = np.clip(iv0, 0.05, 3)
            for i in range(N):
                ahead = 1 if rng.random() < 0.05 else 0
                ex = expiry_after(d0, 30, ahead)
                S0 = price[e, i]
                inc = 2.5 if S0 < 50 else (5 if S0 < 200 else 10)
                K = max(inc, round(S0 / inc) * inc)
                last_k = int(np.searchsorted(days, ex, side="right") - 1)
                if last_k >= D:
                    continue
                path_idx = np.arange(e, last_k + 1)
                T = (ex - days[path_idx]).days.values / 365.0
                S = price[path_idx, i]
                iv_path = iv0[i] * np.exp(np.cumsum(np.r_[0, rng.normal(0, 0.01, len(path_idx) - 1)]))
                for cp in ("C", "P"):
                    is_call = cp == "C"
                    mid = bs.price(S, K, T, 0.0252, iv_path, is_call)
                    half = np.maximum(spread_k[i] * mid, 0.025)
                    bid = np.round(np.maximum(mid - half, 0), 2)
                    ask = np.round(mid + half, 2)
                    ivp = iv_path.copy()
                    ivp[rng.random(len(ivp)) < 0.03] = np.nan
                    cf = cfacshr[path_idx, i]
                    keep_row = rng.random(len(path_idx)) > 0.02
                    keep_row[0] = True
                    n_keep = int(keep_row.sum())
                    path_rows.append((np.full(n_keep, oid), np.full(n_keep, secid[i]),
                                      path_idx[keep_row], bid[keep_row], ask[keep_row],
                                      ivp[keep_row], cf[keep_row]))
                    dlt = bs.delta(S0, K, T[0], 0.0252, iv0[i], is_call)
                    sel_rows.append((secid[i], d0, oid, cp, ex, K, bid[0], ask[0],
                                     0 if rng.random() < 0.04 else int(rng.integers(1, 500)),
                                     int(rng.integers(10, 5000)), iv0[i], float(dlt) + rng.normal(0, 0.005),
                                     np.nan, S0 * 0.01 * np.sqrt(T[0]), np.nan, cf[0], "0", d0, 100, S0))
                    oid += 1
        sel = pd.DataFrame(sel_rows, columns=[
            "secid", "date", "optionid", "cp_flag", "exdate", "strike", "best_bid", "best_offer",
            "volume", "open_interest", "impl_volatility", "delta", "gamma", "vega", "theta",
            "cfadj", "ss_flag", "last_date", "contract_size", "spot"])
        sel.to_parquet(out / f"om_selected_{y}.parquet", index=False)
        cols = [np.concatenate(c) for c in zip(*path_rows)]
        pd.DataFrame({"optionid": cols[0], "secid": cols[1], "date": days[cols[2]],
                      "best_bid": cols[3], "best_offer": cols[4], "impl_volatility": cols[5],
                      "cfadj": cols[6]}).to_parquet(out / f"om_paths_{y}.parquet", index=False)
        print(f"synthetic options {y}: {len(sel):,} selected")
    print("synthetic raw data written to", out)


if __name__ == "__main__":
    main()
