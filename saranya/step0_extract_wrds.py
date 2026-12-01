"""STEP 0 (run this yourself, on any machine with a WRDS account): pull the raw data.

    pip install wrds pandas pyarrow
    python step0_extract_wrds.py --user YOUR_WRDS_USERNAME            # everything, resumable
    python step0_extract_wrds.py --user ... --check                   # only list tables/columns
    python step0_extract_wrds.py --user ... --start 1996 --end 2024

What it writes to data/raw/ (Parquet). Option selection happens in SQL on the WRDS server,
so only about one call and one put per stock-month leave WRDS, plus their daily paths.

  ff_daily, ff_monthly                 Fama-French factors (+ momentum, + 5 factors if available)
  om_selected_{Y}                      month-end candidate options (one per secid x date x C/P)
  om_paths_{Y}                         daily quotes for those optionids until expiry
  om_secprd_{Y}                        OptionMetrics daily stock closes for those secids
  om_distrd                            dividends/distributions (to drop ex-div-before-expiry options)
  om_crsp_link                         WRDS OptionMetrics-CRSP link (secid -> permno, dated)
  crsp_dsf_{Y}, crsp_msf, crsp_names   CRSP legacy stock files for linked permnos
  comp_funda, ccm_link                 Compustat annual + CRSP-Compustat link
  ibes_statsum, ibes_link              I/B/E/S EPS summary (FY1) + WRDS IBES-CRSP link

Each file is skipped if it already exists, so a dropped connection just means re-running.
Every pull prints its row count. Send the whole data/raw folder (or zip) when done.
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent / "data" / "raw"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def sql_dates(dates):
    return ",".join(f"'{pd.Timestamp(d).date()}'::date" for d in dates)


def sql_ints(values):
    return ",".join(str(int(v)) for v in values)


class Puller:
    def __init__(self, user, om_lib):
        import wrds
        self.db = wrds.Connection(wrds_username=user)
        self.om = om_lib
        self._tables = {}

    def tables(self, lib):
        if lib not in self._tables:
            self._tables[lib] = set(self.db.list_tables(library=lib))
        return self._tables[lib]

    def has(self, lib, table):
        try:
            return table in self.tables(lib)
        except Exception:
            return False

    def columns(self, lib, table):
        return set(self.db.describe_table(lib, table)["name"].str.lower())

    def sql(self, query, tries=3):
        for attempt in range(tries):
            try:
                return self.db.raw_sql(query)
            except Exception as exc:  # network hiccups on long pulls
                log(f"  query failed ({exc.__class__.__name__}: {str(exc)[:200]}), retry {attempt + 1}")
                time.sleep(10)
                if attempt == tries - 1:
                    raise

    def first_available(self, candidates):
        for lib, table in candidates:
            if self.has(lib, table):
                return lib, table
        return None


def save(df, name):
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RAW / f"{name}.parquet", index=False)
    log(f"  saved {name}: {len(df):,} rows")


def done(name):
    return (RAW / f"{name}.parquet").exists()


# --------------------------------------------------------------------------- factors

def pull_factors(p, start, end):
    if not done("ff_daily"):
        d = p.sql(f"select date, mktrf, smb, hml, rf, umd from ff.factors_daily "
                  f"where date between '{start - 1}-01-01' and '{end}-12-31'")
        save(d, "ff_daily")
    if not done("ff_monthly"):
        m = p.sql(f"select date, mktrf, smb, hml, rf, umd from ff.factors_monthly "
                  f"where date between '1988-01-01' and '{end}-12-31'")
        five = p.first_available([("ff", "fivefactors_monthly"), ("ff_all", "fivefactors_monthly")])
        cols = p.columns(*five) if five else set()
        if five and {"rmw", "cma"} <= cols:
            f = p.sql(f"select date, rmw, cma from {five[0]}.{five[1]} where date >= '1988-01-01'")
            m["ym"] = pd.to_datetime(m.date).dt.to_period("M")
            f["ym"] = pd.to_datetime(f.date).dt.to_period("M")
            m = m.merge(f[["ym", "rmw", "cma"]], on="ym", how="left").drop(columns="ym")
        else:
            log(f"  five-factor table columns: {sorted(cols)}")
            log("  NOTE: no five-factor table on WRDS. Download F-F_Research_Data_5_Factors_2x3.csv "
                "from Ken French's site into data/raw/ (step2 reads it if present).")
        save(m, "ff_monthly")


# --------------------------------------------------------------------------- OptionMetrics

def month_ends(start, end):
    d = pd.read_parquet(RAW / "ff_daily.parquet")
    d["date"] = pd.to_datetime(d.date)
    d = d[(d.date.dt.year >= start) & (d.date.dt.year <= end)]
    return d.groupby(d.date.dt.to_period("M")).date.max().sort_values()


def pull_options(p, start, end):
    me = month_ends(start, end)
    for year in range(start, end + 1):
        table = f"opprcd{year}"
        if not p.has(p.om, table):
            log(f"{p.om}.{table} not available, skipping year {year}")
            continue
        dates = me[me.dt.year == year]
        if dates.empty:
            continue
        name = f"om_selected_{year}"
        if not done(name):
            cols = p.columns(p.om, table)
            expiry = "and (o.expiry_indicator is null or o.expiry_indicator = '')" \
                if "expiry_indicator" in cols else ""
            extra = ", o.contract_size" if "contract_size" in cols else ""
            q = f"""
            with s as (
                select secid, date, abs(close) as spot from {p.om}.secprd
                where date in ({sql_dates(dates)}) and close is not null and close <> 0
            ), o as (
                select o.secid, o.date, o.optionid, o.cp_flag, o.exdate,
                       o.strike_price / 1000.0 as strike, o.best_bid, o.best_offer,
                       o.volume, o.open_interest, o.impl_volatility, o.delta, o.gamma,
                       o.vega, o.theta, o.cfadj, o.ss_flag, o.last_date{extra}, s.spot
                from {p.om}.{table} o join s on o.secid = s.secid and o.date = s.date
                where o.date in ({sql_dates(dates)})
                  and o.exdate - o.date > 30 and o.exdate - o.date <= 120
                  and o.ss_flag = '0' {expiry}
                  -- liquidity filters BEFORE picking the closest-to-ATM contract (see diag_selection.py)
                  and o.volume > 0 and o.best_bid > 0 and o.best_bid < o.best_offer
                  and (o.best_bid + o.best_offer) / 2 >= 0.125
                  and s.spot / (o.strike_price / 1000.0) between 0.8 and 1.2
            )
            select distinct on (secid, date, cp_flag) * from o
            order by secid, date, cp_flag, exdate, abs(strike / spot - 1), optionid
            """
            log(f"selecting month-end options {year}")
            save(p.sql(q), name)

        sel = pd.read_parquet(RAW / f"{name}.parquet")
        name = f"om_paths_{year}"
        if not done(name):
            last = pd.to_datetime(sel.exdate).max().date()
            by_secid = sel.dropna(subset=["optionid"]).groupby("secid").optionid.apply(
                lambda x: sorted(set(x.astype(int))))
            secids = list(by_secid.index)
            parts = []
            for tbl_year in (year, year + 1):
                tbl = f"opprcd{tbl_year}"
                if not p.has(p.om, tbl):
                    continue
                # filter on secid as well as optionid so WRDS can use its (secid, date) index
                for i in range(0, len(secids), 400):
                    chunk = secids[i:i + 400]
                    ids = [o for s in chunk for o in by_secid[s]]
                    q = f"""select optionid, secid, date, best_bid, best_offer, impl_volatility, cfadj
                            from {p.om}.{tbl}
                            where secid in ({sql_ints(chunk)}) and optionid in ({sql_ints(ids)})
                              and date >= '{year}-01-01' and date <= '{last}'"""
                    parts.append(p.sql(q))
                log(f"  paths {year}: table {tbl} done")
            save(pd.concat(parts, ignore_index=True), name)

    # stock closes for every secid we selected, by calendar year (covers spill-over into next year)
    selected = {}
    for year in range(start, end + 1):
        f = RAW / f"om_selected_{year}.parquet"
        if f.exists():
            selected[year] = set(pd.read_parquet(f, columns=["secid"]).secid.astype(int))
    for year in range(start, end + 2):
        name = f"om_secprd_{year}"
        secids = selected.get(year, set()) | selected.get(year - 1, set())
        if done(name) or not secids:
            continue
        ids = sorted(secids)
        parts = []
        for i in range(0, len(ids), 3000):
            q = f"""select secid, date, close, cfadj from {p.om}.secprd
                    where secid in ({sql_ints(ids[i:i + 3000])})
                      and date between '{year}-01-01' and '{year}-12-31'"""
            parts.append(p.sql(q))
        log(f"secprd {year}")
        save(pd.concat(parts, ignore_index=True), name)

    if not done("om_distrd"):
        save(p.sql(f"select secid, ex_date, amount, distr_type from {p.om}.distrd "
                   f"where ex_date >= '{start}-01-01' and amount > 0"), "om_distrd")


def pull_links(p):
    if not done("om_crsp_link"):
        hit = p.first_available([("wrdsapps_link_crsp_optionm", "opcrsphist"),
                                 ("wrdsapps", "opcrsphist")])
        if not hit:
            sys.exit("Cannot find the OptionMetrics-CRSP link table (opcrsphist). "
                     "Check WRDS > Linking Suite > OptionMetrics-CRSP and tell Claude its library name.")
        save(p.sql(f"select secid, permno, sdate, edate, score from {hit[0]}.{hit[1]}"), "om_crsp_link")
    if not done("ibes_link"):
        hit = p.first_available([("wrdsapps_link_crsp_ibes", "ibcrsphist"), ("wrdsapps", "ibcrsphist")])
        if hit:
            save(p.sql(f"select ticker, permno, sdate, edate, score from {hit[0]}.{hit[1]}"), "ibes_link")
        else:
            log("  NOTE: IBES-CRSP link not found; DISP will be missing.")


# --------------------------------------------------------------------------- CRSP, Compustat, IBES

def pull_crsp(p, start, end):
    link = pd.read_parquet(RAW / "om_crsp_link.parquet")
    permnos = sorted(link.permno.dropna().astype(int).unique())
    log(f"{len(permnos):,} linked permnos")
    if not done("crsp_names"):
        save(p.sql("select permno, namedt, nameendt, shrcd, exchcd from crsp.msenames"), "crsp_names")
    if not done("crsp_msf"):
        parts = []
        for i in range(0, len(permnos), 3000):
            q = f"""select permno, date, ret, prc, shrout, cfacshr, vol from crsp.msf
                    where permno in ({sql_ints(permnos[i:i + 3000])})
                      and date between '1988-01-01' and '{end}-12-31'"""
            parts.append(p.sql(q))
        save(pd.concat(parts, ignore_index=True), "crsp_msf")
    for year in range(start - 1, end + 1):
        name = f"crsp_dsf_{year}"
        if done(name):
            continue
        parts = []
        for i in range(0, len(permnos), 3000):
            q = f"""select permno, date, ret, prc, vol, shrout, cfacshr from crsp.dsf
                    where permno in ({sql_ints(permnos[i:i + 3000])})
                      and date between '{year}-01-01' and '{year}-12-31'"""
            parts.append(p.sql(q))
        log(f"crsp dsf {year}")
        save(pd.concat(parts, ignore_index=True), name)


def pull_compustat(p, end):
    if not done("comp_funda"):
        fields = ["at", "che", "ni", "ib", "dp", "revt", "sale", "oiadp", "ebit", "ceq", "seq",
                  "txditc", "pstk", "pstkrv", "pstkl", "act", "lct", "re", "lt", "sstk", "prstkc",
                  "dv", "dltis", "dltr", "dlcch"]
        have = p.columns("comp", "funda")
        fields = [f for f in fields if f in have]
        q = f"""select gvkey, datadate, fyear, {", ".join(fields)} from comp.funda
                where indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' and consol = 'C'
                  and datadate between '1985-01-01' and '{end}-12-31'"""
        save(p.sql(q), "comp_funda")
    if not done("ccm_link"):
        q = """select gvkey, lpermno as permno, linkdt, linkenddt from crsp.ccmxpf_lnkhist
               where linktype in ('LU', 'LC') and linkprim in ('P', 'C')"""
        save(p.sql(q), "ccm_link")


def pull_ibes(p, start, end):
    if done("ibes_statsum"):
        return
    q = f"""select ticker, statpers, meanest, stdev, numest from ibes.statsum_epsus
            where fpi = '1' and measure = 'EPS'
              and statpers between '{start - 1}-01-01' and '{end}-12-31'"""
    save(p.sql(q), "ibes_statsum")


# --------------------------------------------------------------------------- main

def check(p):
    for lib, table in [(p.om, "opprcd2010"), (p.om, "secprd"), (p.om, "distrd"),
                       ("crsp", "dsf"), ("crsp", "msf"), ("crsp", "msenames"),
                       ("comp", "funda"), ("crsp", "ccmxpf_lnkhist"), ("ibes", "statsum_epsus"),
                       ("ff", "factors_daily"), ("ff", "factors_monthly")]:
        try:
            print(f"{lib}.{table}: {sorted(p.columns(lib, table))}")
        except Exception as exc:
            print(f"{lib}.{table}: NOT AVAILABLE ({exc.__class__.__name__})")
    years = sorted(t for t in p.tables(p.om) if t.startswith("opprcd"))
    print("option price tables:", years[:2], "...", years[-2:])
    for lib, table in [("wrdsapps_link_crsp_optionm", "opcrsphist"), ("wrdsapps", "opcrsphist"),
                       ("wrdsapps_link_crsp_ibes", "ibcrsphist"), ("wrdsapps", "ibcrsphist"),
                       ("ff", "fivefactors_monthly")]:
        print(f"{lib}.{table}: {'yes' if p.has(lib, table) else 'no'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--start", type=int, default=1996)
    ap.add_argument("--end", type=int, default=2024)
    ap.add_argument("--om-lib", default="optionm")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    p = Puller(a.user, a.om_lib)
    if a.check:
        check(p)
        return
    pull_factors(p, a.start, a.end)
    pull_links(p)
    pull_options(p, a.start, a.end)
    pull_crsp(p, a.start, a.end)
    pull_compustat(p, a.end)
    pull_ibes(p, a.start, a.end)
    log("all pulls done")


if __name__ == "__main__":
    main()
