"""Cross-sectional prediction of 20-session delta-hedged call returns.

Run model.py to use data/stocks.csv as the CRSP input.
Dependencies: pandas, numpy, scikit-learn. Raw inputs are read-only.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DEFAULT_STOCKS = ROOT / "data" / "stocks.csv"
TICKERS = {"AAPL", "MSFT", "JPM", "GS", "JNJ", "PFE", "XOM", "CVX", "KO", "PG"}
HOLD = 20
LOOKBACK = 60
FACTORS = ["mktrf", "smb", "hml"]
FEATURES = ["idio_vol", "impl_volatility", "gamma", "vega", "theta"]
PERIODS = {
    "train": (2010, 2014),
    "validation": (2016, 2017),
    "test": (2019, 2019),
    "covid": (2020, 2020),
}
STOCK_COLUMNS = {
    "ticker": "ticker", "dlycaldt": "date", "hdrcusip": "stock_cusip",
    "permno": "permno", "dlyprc": "stock_price", "dlyret": "stock_return",
    "dlyorddivamt": "ordinary_dividend", "dlynonorddivamt": "other_dividend",
    "dlybid": "stock_bid", "dlyask": "stock_ask", "dlyfacprc": "price_factor",
    "dlycumfacshr": "share_factor", "dlycumfacpr": "cumulative_price_factor",
}
OPTION_COLUMNS = [
    "secid", "date", "exdate", "optionid", "ticker", "cusip", "cp_flag",
    "strike_price", "best_bid", "best_offer", "impl_volatility", "delta",
    "gamma", "vega", "theta", "contract_size", "ss_flag", "cfadj",
]
KEY = ["secid", "optionid", "date"]


def inspect(name, frame, date_column):
    dates = pd.to_datetime(frame[date_column], errors="raise")
    print(f"\n{name}: {frame.shape}, dates {dates.min().date()} to {dates.max().date()}")
    print("Columns:", ", ".join(frame.columns))
    print("Missing counts:", frame.isna().sum().to_dict())


def require_unique(frame, keys, name):
    duplicates = frame.duplicated(keys, keep=False)
    print(f"{name}: {duplicates.sum():,} rows with duplicate keys {keys}")
    if duplicates.any():
        raise ValueError(f"{name} has duplicate keys: {frame.loc[duplicates, keys].head()}")


def load_stocks_and_factors(stock_path=DEFAULT_STOCKS):
    headers = pd.read_csv(stock_path, nrows=0).columns
    normalized = headers.str.strip().str.lower()
    if normalized.has_duplicates:
        raise ValueError("CRSP has duplicate column names after lowercasing.")
    missing = sorted(set(STOCK_COLUMNS) - set(normalized))
    if missing:
        raise ValueError(f"CRSP is missing required columns: {', '.join(missing)}")
    # Read CUSIP as text before normalization so leading zeros survive.
    header_cusip = headers[normalized == "hdrcusip"][0]
    stocks = pd.read_csv(stock_path, dtype={header_cusip: "string"})
    inspect("CRSP", stocks, headers[normalized == "dlycaldt"][0])
    stocks.columns = normalized
    factors = pd.read_csv(ROOT / "data/fama.csv")
    inspect("Fama-French", factors, "date")
    stocks = stocks[list(STOCK_COLUMNS)].rename(columns=STOCK_COLUMNS)
    stocks["date"] = pd.to_datetime(stocks["date"])
    factors["date"] = pd.to_datetime(factors["date"])
    stocks["ticker"] = stocks["ticker"].str.strip().str.upper()
    stocks["stock_cusip"] = stocks["stock_cusip"].str.strip().str.upper()
    stocks = stocks.loc[stocks.ticker.isin(TICKERS)].copy()
    require_unique(stocks, ["ticker", "date"], "CRSP universe")
    require_unique(factors, ["date"], "Fama-French")
    print(stocks.groupby("ticker").date.agg(["size", "min", "max"]).to_string())

    # These WRDS exports already use decimal returns and decimal daily RF.
    # Magnitude checks catch common unit mistakes. They cannot infer units.
    rates = FACTORS + ["rf"]
    print("Decimal-unit checks, maximum absolute observations:",
          stocks.stock_return.abs().max(), factors[rates].abs().max().to_dict())
    if (stocks.stock_return.abs().gt(1).any()
            or factors[FACTORS].abs().gt(0.5).any().any()
            or factors.rf.abs().gt(0.01).any()):
        raise ValueError("Unexpected return magnitudes. Confirm the export units.")
    if not np.isfinite(factors[rates]).all().all():
        raise ValueError("Missing or invalid daily factor observations.")
    calendar = pd.DatetimeIndex(factors.date.sort_values(), name="date")
    factors["session"] = calendar.get_indexer(factors.date)
    stocks = stocks.merge(factors, on="date", how="left", validate="many_to_one")
    if stocks.session.isna().any():
        raise ValueError("Some stock dates are missing from the factor calendar.")
    stocks = stocks.sort_values(["ticker", "date"]).reset_index(drop=True)
    stocks["dividend"] = stocks.ordinary_dividend + stocks.other_dividend
    # CRSP can flag a quote-derived close with a negative price convention.
    stocks["stock_price"] = stocks.stock_price.abs()
    # Mark shares at CRSP close and center the quoted spread on that mark.
    stocks["stock_half_spread"] = (stocks.stock_ask - stocks.stock_bid) / 2
    stocks["stock_ok"] = (
        np.isfinite(stocks[["stock_price", "stock_bid", "stock_ask"]]).all(axis=1)
        & stocks.stock_price.gt(0) & stocks.stock_bid.gt(0)
        & stocks.stock_ask.ge(stocks.stock_bid)
    )
    stocks["idio_vol"] = np.nan
    for _, history in stocks.groupby(["ticker", "permno"]):
        excess = (history.stock_return - history.rf).to_numpy()
        design = np.column_stack([np.ones(len(history)), history[FACTORS]])
        sessions = history.session.to_numpy()
        for end in range(LOOKBACK - 1, len(history)):
            start = end - LOOKBACK + 1
            y, x = excess[start:end + 1], design[start:end + 1]
            if sessions[end] - sessions[start] != LOOKBACK - 1 or not np.isfinite(y).all():
                continue
            coefficients, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
            if rank == x.shape[1]:
                # Daily sample standard deviation of the 60 fitted residuals.
                stocks.loc[history.index[end], "idio_vol"] = np.std(y - x @ coefficients, ddof=1)
    print("Finite 60-session idiosyncratic volatilities:", stocks.idio_vol.notna().sum())
    return stocks, calendar


def load_options(stocks):
    # Audit the raw file in chunks. Keep calls on covered stock dates, including
    # invalid quotes and observations that fail the entry filters.
    missing = None
    date_min, date_max = None, None
    raw_count = 0
    parts = []
    stock_dates = stocks[["ticker", "date", "stock_cusip", "permno"]]
    dtype = {col: "string" for col in ["cusip", "ticker", "cp_flag", "ss_flag", "expiry_indicator"]}
    for chunk in pd.read_csv(ROOT / "data/options.csv", chunksize=200_000, dtype=dtype):
        if missing is None:
            missing = pd.Series(0, index=chunk.columns)
        missing += chunk.isna().sum()
        raw_count += len(chunk)
        chunk["date"] = pd.to_datetime(chunk["date"], errors="raise")
        low, high = chunk.date.min(), chunk.date.max()
        date_min = low if date_min is None else min(date_min, low)
        date_max = high if date_max is None else max(date_max, high)
        chunk["ticker"] = chunk.ticker.str.strip().str.upper()
        chunk["cusip"] = chunk.cusip.str.strip().str.upper()
        calls = chunk.loc[chunk.cp_flag.eq("C") & chunk.ticker.isin(TICKERS), OPTION_COLUMNS]
        matched = calls.merge(stock_dates, on=["ticker", "date"], validate="many_to_one")
        if not matched.empty:
            parts.append(matched)
    print(f"\nOptionMetrics: ({raw_count:,}, {len(missing)}), dates {date_min.date()} to {date_max.date()}")
    print("Columns:", ", ".join(missing.index))
    print("Missing counts:", missing.to_dict())
    if not parts:
        raise ValueError("No option calls overlap with the CRSP universe.")
    options = pd.concat(parts, ignore_index=True)
    del parts
    require_unique(options, KEY, "OptionMetrics calls on overlapping CRSP dates")
    # HdrCUSIP can differ from an issue's historical CUSIP after a corporate
    # change. XOM's 2026 Form 25 documents replacement of 30231G102 with
    # 30233Q108 on July 1, 2026. CRSP's header can show the successor on old
    # rows. Limit this verified bridge to the specific pair and security IDs.
    # https://investor.exxonmobil.com/sec-filings/all-sec-filings/content/0000876661-26-000593/ruleprovisionnotice.htm
    xom_history = (
        options.ticker.eq("XOM") & options.permno.eq(11850) & options.secid.eq(104533)
        & options.cusip.eq("30231G10") & options.stock_cusip.eq("30233Q10")
        & options.date.between("2010-01-01", "2020-12-31")
    ).fillna(False)
    print(f"XOM option rows matched via documented historical CUSIP: {xom_history.sum():,}")
    verified = (
        options.cusip.str.fullmatch(r"[A-Z0-9]{8}")
        & (options.cusip.eq(options.stock_cusip) | xom_history)
        & options.secid.notna() & options.optionid.notna()
    ).fillna(False)
    if (~verified).any():
        print("Excluded unverified option links (OptionMetrics CUSIP, CRSP header CUSIP):")
        mismatches = options.loc[~verified].groupby(
            ["ticker", "cusip", "stock_cusip"], dropna=False
        ).size()
        print(mismatches.to_string())
    options = options.loc[verified].drop(columns=["stock_cusip", "permno"])
    if options.empty:
        raise ValueError("No option rows have verified CRSP security identifiers.")
    options = options.merge(stocks, on=["ticker", "date"], validate="many_to_one")
    options = options.sort_values(KEY).reset_index(drop=True)
    options["exdate"] = pd.to_datetime(options.exdate, errors="raise")
    options["strike"] = options.strike_price / 1000
    options["midpoint"] = (options.best_bid + options.best_offer) / 2
    options["option_half_spread"] = (options.best_offer - options.best_bid) / 2
    options["quote_ok"] = (
        np.isfinite(options[["best_bid", "best_offer"]]).all(axis=1)
        & options.best_bid.gt(0) & options.best_offer.ge(options.best_bid)
    )
    options["delta_ok"] = options.delta.between(0, 1)
    options["standard"] = (
        options.ss_flag.eq("0") & options.contract_size.eq(100)
    ).fillna(False).astype(bool)
    print("Merged observations:", options.shape)
    print(options[["date", "ticker", "cusip", "permno", "secid", "optionid",
                   "stock_price", "strike", "midpoint", "rf", "idio_vol"]].head().to_string(index=False))
    return options


def entry_rows(options, calendar):
    # Closing data are assumed observable and executable at that same close.
    # This idealization also applies to the daily delta rebalance.
    dte = (options.exdate - options.date).dt.days
    exit_session = options.session.to_numpy(dtype=int) + HOLD
    exit_date = calendar.take(np.minimum(exit_session, len(calendar) - 1))
    valid = (
        options.standard & options.stock_ok & options.quote_ok & options.delta_ok
        & options.stock_price.div(options.strike).between(0.95, 1.05)
        & dte.between(30, 60) & (exit_session < len(calendar))
        & options.exdate.gt(exit_date)
        & np.isfinite(options[FEATURES]).all(axis=1)
        & options.impl_volatility.gt(0) & options.gamma.ge(0) & options.vega.ge(0)
    )
    return np.flatnonzero(valid)


def complete_windows(options, entries):
    # Each contract is sorted by session. Matching endpoint IDs and a session
    # difference of 20 establish continuity because duplicate keys are rejected.
    last = entries + HOLD
    inside = last < len(options)
    entries, last = entries[inside], last[inside]
    fields = {col: options[col].to_numpy() for col in [
        "secid", "optionid", "session", "permno", "exdate", "standard",
        "quote_ok", "stock_ok", "delta_ok", "strike", "cfadj", "share_factor",
        "cumulative_price_factor", "price_factor", "dividend",
    ]}
    keep = (
        (fields["secid"][entries] == fields["secid"][last])
        & (fields["optionid"][entries] == fields["optionid"][last])
        & (fields["session"][last] - fields["session"][entries] == HOLD)
    )
    print(f"Entries lacking consecutive same-contract quotes: {len(inside) - keep.sum():,}")
    entries = entries[keep]
    valid = np.ones(len(entries), dtype=bool)
    unchanged = np.ones(len(entries), dtype=bool)
    for day in range(HOLD + 1):
        row = entries + day
        valid &= fields["quote_ok"][row] & fields["stock_ok"][row]
        if day < HOLD:
            valid &= fields["delta_ok"][row]
        if day:
            valid &= np.isfinite(fields["dividend"][row])
            # The export lacks a dated option deliverable and contract mapping.
            # Exclude transitions rather than guess split ratios or cash terms
            # for the option. CRSP factors also catch split-type distributions.
            unchanged &= fields["price_factor"][row] == 1
        unchanged &= fields["standard"][row]
        for col in ["strike", "cfadj", "share_factor", "cumulative_price_factor", "permno", "exdate"]:
            unchanged &= fields[col][row] == fields[col][entries]
        for col in ["cfadj", "share_factor", "cumulative_price_factor"]:
            unchanged &= np.isfinite(fields[col][row]) & (fields[col][row] > 0)
    print(f"Continuous windows with invalid pricing, delta or dividends: {(~valid).sum():,}")
    print(f"Continuous windows with an adjustment or unverifiable terms: {(~unchanged).sum():,}")
    return entries[valid & unchanged]


def simulate(options, entries, side, worked=False):
    """Run the cash ledger for one standard contract per entry (side = +1 or -1)."""
    columns = ["midpoint", "stock_price", "delta", "option_half_spread",
               "stock_half_spread", "dividend", "rf", "contract_size"]
    prices = {col: options[col].to_numpy() for col in columns}
    size = prices["contract_size"][entries]
    option_open = side * size * prices["midpoint"][entries]
    shares = -side * size * prices["delta"][entries]
    spot = prices["stock_price"][entries]

    # Self-financing position. Cash receives short-sale proceeds and pays
    # for purchases. Positive and negative cash earn/pay the same daily RF.
    # No rebate haircut, stock borrow fee, margin charges, or market impact.
    gross_cash = -(option_open + shares * spot)
    costs = size * prices["option_half_spread"][entries] + abs(shares) * prices["stock_half_spread"][entries]
    net_cash = gross_cash - costs
    audit = []
    if worked:
        audit.append((options.date.iloc[entries[0]], 0., 0., 0., 0.,
                      shares[0], costs[0], gross_cash[0], net_cash[0]))
    for day in range(1, HOLD + 1):
        row = entries + day
        spot = prices["stock_price"][row]
        # The prior close's shares earn today's stock move and cash dividend.
        # RF dated today accrues on the cash held from yesterday's close.
        dividend_cash = shares * prices["dividend"][row]
        gross_interest = gross_cash * prices["rf"][row]
        net_interest = net_cash * prices["rf"][row]
        new_shares = np.zeros(len(entries)) if day == HOLD else -side * size * prices["delta"][row]
        trade_shares = new_shares - shares
        stock_cash = -trade_shares * spot
        fee = abs(trade_shares) * prices["stock_half_spread"][row]
        trade_cash = stock_cash
        if day == HOLD:
            trade_cash = stock_cash + side * size * prices["midpoint"][row]
            fee = fee + size * prices["option_half_spread"][row]
        gross_cash += gross_interest + dividend_cash + trade_cash
        net_cash += net_interest + dividend_cash + trade_cash - fee
        costs += fee
        if worked:
            option_move = side * size * (prices["midpoint"][row] - prices["midpoint"][row - 1])
            hedge_move = shares * (spot - prices["stock_price"][row - 1])
            audit.append((options.date.iloc[row[0]], option_move[0], hedge_move[0],
                          dividend_cash[0], gross_interest[0], trade_shares[0],
                          fee[0], gross_cash[0], net_cash[0]))
        shares = new_shares
    if worked:
        ledger = pd.DataFrame(audit, columns=[
            "date", "option_move", "hedge_move", "dividend", "gross_interest",
            "shares_traded", "spread_cost", "gross_cash", "net_cash",
        ])
        np.testing.assert_allclose(
            ledger[["option_move", "hedge_move", "dividend", "gross_interest"]].sum().sum(),
            gross_cash[0], atol=1e-8,
        )
        numeric = ledger.select_dtypes(include="number").columns
        ledger[numeric] = ledger[numeric].round(4)
        print(ledger.to_string(index=False))
    # Fixed gross entry exposure is the capital proxy for either direction.
    # Unlike the initial net debit, it stays positive even with short proceeds.
    capital = abs(option_open) + abs(size * prices["delta"][entries] * prices["stock_price"][entries])
    return pd.DataFrame({
        "capital": capital, "gross_pnl": gross_cash, "net_pnl": net_cash,
        "transaction_cost": costs, "gross_return": gross_cash / capital,
        "net_return": net_cash / capital,
    }, index=entries)


def build_dataset(options, calendar):
    entries = entry_rows(options, calendar)
    print(f"\nPredictable entry observations: {len(entries):,}")
    complete = complete_windows(options, entries)
    if not len(complete):
        raise ValueError("No complete 20-session holding windows with verifiable terms.")
    msft = complete[options.ticker.to_numpy()[complete] == "MSFT"]
    if not len(msft):
        raise ValueError("No complete Microsoft window is available for validation.")
    row = options.loc[msft[0]]
    print(f"\nWorked MSFT call {row.optionid}, entry {row.date.date()}, "
          f"strike {row.strike:.2f}, option midpoint {row.midpoint:.2f}, "
          f"stock close {row.stock_price:.2f}, delta {row.delta:.4f}")
    worked = simulate(options, msft[:1], 1, worked=True)
    worked_short = simulate(options, msft[:1], -1)
    np.testing.assert_allclose(worked.gross_pnl, -worked_short.gross_pnl, atol=1e-8)
    np.testing.assert_allclose(worked.transaction_cost, worked_short.transaction_cost)
    if not (worked.net_pnl.iloc[0] < worked.gross_pnl.iloc[0]):
        raise ValueError("Microsoft ledger did not deduct execution costs.")
    print(pd.concat([worked, worked_short], ignore_index=True)
          .set_axis(["long", "short"]).round(6).to_string())

    universe = options.loc[entries, [
        "ticker", "secid", "permno", "cusip", "optionid", "date", "exdate",
        "strike", *FEATURES,
    ]].rename(columns={"date": "entry_date", "exdate": "expiration"})
    universe["exit_date"] = calendar.take(options.session.to_numpy(dtype=int)[entries] + HOLD)
    long = simulate(options, complete, 1)
    short = simulate(options, complete, -1).drop(columns="capital").add_prefix("short_")
    np.testing.assert_allclose(long.gross_pnl, -short.short_gross_pnl, atol=1e-8)
    universe = universe.join(long).join(short).sort_values(["entry_date", "secid", "optionid"])
    dataset = universe.dropna(subset=["net_return"])
    if not np.isfinite(dataset[[*FEATURES, "gross_return", "net_return"]]).all().all():
        raise ValueError("Nonfinite feature or target in the final dataset.")
    print(f"\nComplete feature/target dataset: {dataset.shape}")
    print(dataset[[*FEATURES, "gross_return", "net_return", "transaction_cost"]]
          .describe(percentiles=[0.01, 0.5, 0.99]).round(6).to_string())
    output = ROOT / "ml_dataset.csv"
    dataset.to_csv(output, index=False)
    print("Saved", output)
    return universe, dataset


def period_rows(frame, years):
    start, end = years
    return frame.loc[frame.entry_date.dt.year.ge(start) & frame.exit_date.dt.year.le(end)].copy()


def spearman(y, prediction):
    # Correlate average ranks, including ties. Undefined dates stay missing.
    if len(y) < 2 or y.nunique() < 2 or prediction.nunique() < 2:
        return np.nan
    return y.rank().corr(prediction.rank())


def evaluate(frame, prediction, training_mean):
    y = frame.net_return
    denominator = np.square(y - training_mean).sum()
    daily = frame.assign(prediction=prediction).groupby("entry_date")[
        ["net_return", "prediction"]
    ].apply(lambda group: spearman(group.net_return, group.prediction))
    return {
        "mse": mean_squared_error(y, prediction),
        "oos_r2": 1 - np.square(y - prediction).sum() / denominator if denominator else np.nan,
        "pooled_spearman": spearman(y, pd.Series(prediction, index=y.index)),
        "avg_daily_spearman": daily.mean(),
        "rank_dates": daily.count(),
    }


def standardized_coefficient_table(models):
    """Compare linear-model coefficients after feature standardization."""
    rows = []
    for model_name, model in models.items():
        for feature, coefficient in zip(FEATURES, model.coef_):
            rows.append({
                "model": model_name,
                "feature": feature,
                "coefficient": coefficient,
                "absolute_coefficient": abs(coefficient),
                "direction": "higher predicted return" if coefficient > 0 else
                             "lower predicted return" if coefficient < 0 else "no effect",
            })
    return pd.DataFrame(rows).sort_values(
        ["model", "absolute_coefficient"], ascending=[True, False]
    )


def backtest(candidates, calendar, years):
    sessions = calendar[(calendar.year >= years[0]) & (calendar.year <= years[1])]
    by_date = dict(tuple(candidates.groupby("entry_date")))
    records = []
    for start in range(0, len(sessions) - HOLD, HOLD):
        date = sessions[start]
        ranked = by_date.get(date, candidates.iloc[:0]).sort_values(
            ["prediction", "secid", "optionid"]
        )
        count = len(ranked) // 5
        gross = net = 0.0
        status = "cash"
        if count:
            long, short = ranked.tail(count), ranked.head(count)
            if long.net_return.isna().any() or short.short_net_return.isna().any():
                # Rank the entire entry-date universe before checking outcomes.
                # A missing selected leg makes that realized portfolio unknown.
                gross = net = np.nan
                status = "missing_selected_outcome"
            else:
                gross = (long.gross_return.mean() + short.short_gross_return.mean()) / 2
                net = (long.net_return.mean() + short.short_net_return.mean()) / 2
                status = "invested"
        records.append((date, sessions[start + HOLD], count, status, gross, net))
    result = pd.DataFrame(records, columns=[
        "entry_date", "exit_date", "positions_per_side", "status", "gross_return", "net_return",
    ])
    # Equal capital per contract with half the book per side. The capital proxy
    # is a zero-interest reserve, so reported returns are strategy P&L divided
    # by capital. Financing of the trades is already in the cash ledger.
    for kind in ["gross", "net"]:
        result[f"cumulative_{kind}"] = (1 + result[f"{kind}_return"]).cumprod(skipna=False) - 1
    net_returns = result.net_return
    sharpe = np.nan
    if len(net_returns) >= 2 and net_returns.notna().all() and net_returns.std() > 0:
        sharpe = np.sqrt(252 / HOLD) * net_returns.mean() / net_returns.std()
    result["annualized_net_sharpe"] = sharpe
    print(result.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"Annualized net Sharpe (zero reserve return, 252 sessions/year): {sharpe:.6f}")
    return result


def fit_and_report(stocks, universe, dataset, calendar):
    splits = {name: period_rows(dataset, years) for name, years in PERIODS.items()}
    print("\nComplete sample sizes:", {name: len(frame) for name, frame in splits.items()})
    coverage = {}
    for name, (start, end) in PERIODS.items():
        expected = calendar[(calendar.year >= start) & (calendar.year <= end)]
        observed = stocks.loc[stocks.date.isin(expected)]
        expected_count = len(expected) * len(TICKERS)
        coverage[name] = (set(expected.year) == set(range(start, end + 1))
                          and len(observed) == expected_count)
        print(f"{name} CRSP coverage: {len(observed):,}/{expected_count:,} stock-sessions")
    train, validation = splits["train"], splits["validation"]
    if not all(coverage[name] and len(splits[name]) for name in ["train", "validation"]):
        print("Model fitting and scored backtests require complete CRSP training and validation "
              "coverage and labeled rows in both periods. See the coverage report above.")
        return

    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[FEATURES])
    x_val = scaler.transform(validation[FEATURES])
    models = {"ols": LinearRegression().fit(x_train, train.net_return)}
    ridge_candidates = {}
    for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0]:
        ridge = Ridge(alpha=alpha).fit(x_train, train.net_return)
        mse = mean_squared_error(validation.net_return, ridge.predict(x_val))
        ridge_candidates[alpha] = (mse, ridge)
    alpha = min(ridge_candidates, key=lambda value: ridge_candidates[value][0])
    models["ridge"] = ridge_candidates[alpha][1]
    print("Ridge validation MSE by alpha:",
          {value: item[0] for value, item in ridge_candidates.items()}, "Selected:", alpha)

    # LASSO can set weak predictors exactly to zero. Elastic net combines
    # LASSO's feature selection with ridge's treatment of correlated features.
    regularized_candidates = []
    for lasso_alpha in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]:
        model = Lasso(alpha=lasso_alpha, max_iter=100_000).fit(
            x_train, train.net_return
        )
        regularized_candidates.append({
            "model": "lasso", "alpha": lasso_alpha, "l1_ratio": 1.0,
            "validation_mse": mean_squared_error(
                validation.net_return, model.predict(x_val)
            ),
            "fitted_model": model,
        })
    for elastic_alpha in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]:
        for l1_ratio in [0.25, 0.50, 0.75]:
            model = ElasticNet(
                alpha=elastic_alpha, l1_ratio=l1_ratio, max_iter=100_000
            ).fit(x_train, train.net_return)
            regularized_candidates.append({
                "model": "elastic_net", "alpha": elastic_alpha,
                "l1_ratio": l1_ratio,
                "validation_mse": mean_squared_error(
                    validation.net_return, model.predict(x_val)
                ),
                "fitted_model": model,
            })

    tuning = pd.DataFrame([
        {key: value for key, value in candidate.items() if key != "fitted_model"}
        for candidate in regularized_candidates
    ]).sort_values(["model", "validation_mse"])
    tuning.to_csv(ROOT / "regularization_tuning.csv", index=False)
    for model_name in ["lasso", "elastic_net"]:
        candidates = [
            candidate for candidate in regularized_candidates
            if candidate["model"] == model_name
        ]
        best = min(candidates, key=lambda candidate: candidate["validation_mse"])
        models[model_name] = best["fitted_model"]
        print(
            f"Selected {model_name}: alpha={best['alpha']}, "
            f"l1_ratio={best['l1_ratio']}, "
            f"validation MSE={best['validation_mse']:.10f}"
        )

    coefficients = standardized_coefficient_table(models)
    coefficients.to_csv(ROOT / "model_coefficients.csv", index=False)
    print("\nStandardized model coefficients")
    print(coefficients.round(8).to_string(index=False))
    training_mean = train.net_return.mean()
    print(f"Out-of-sample R-squared benchmark: constant training mean ({training_mean:.8f}).")

    metrics, portfolios = [], []
    for name in ["test", "covid"]:
        frame = splits[name]
        if not coverage[name] or frame.empty:
            print(f"Skipping {name}: incomplete CRSP coverage or no labeled rows.")
            continue
        x_eval = scaler.transform(frame[FEATURES])
        candidates = period_rows(universe, PERIODS[name])
        x_universe = scaler.transform(candidates[FEATURES])
        for label, model in models.items():
            metrics.append({"period": name, "model": label,
                            **evaluate(frame, model.predict(x_eval), training_mean)})
            print(f"\n{name} {label} portfolio")
            ranked_universe = candidates.assign(prediction=model.predict(x_universe))
            report = backtest(ranked_universe, calendar, PERIODS[name])
            portfolios.append(report.assign(period=name, model=label, universe="entry_eligible"))
            # The same sort on complete windows is descriptive only. Future
            # quote and delta availability is unknown at formation, so this
            # sample can introduce selection bias in the portfolio returns.
            print(f"\n{name} {label} portfolio, retrospective complete-window sample")
            complete_report = backtest(
                ranked_universe.dropna(subset=["net_return", "short_net_return"]),
                calendar, PERIODS[name],
            )
            portfolios.append(complete_report.assign(
                period=name, model=label, universe="retrospective_complete_windows",
            ))
    if metrics:
        summary = pd.DataFrame(metrics)
        print("\nOut-of-sample metrics\n", summary.round(6).to_string(index=False))
        summary.to_csv(ROOT / "model_metrics.csv", index=False)
        pd.concat(portfolios, ignore_index=True).to_csv(ROOT / "portfolio_returns.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stocks", type=Path, default=DEFAULT_STOCKS,
                        help="Path to a CRSP CIZ Daily Stock File CSV (default: data/stocks.csv)")
    args = parser.parse_args()
    stocks, calendar = load_stocks_and_factors(args.stocks)
    options = load_options(stocks)
    universe, dataset = build_dataset(options, calendar)
    fit_and_report(stocks, universe, dataset, calendar)


if __name__ == "__main__":
    main()
