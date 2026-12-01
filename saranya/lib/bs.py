"""Black-Scholes pricing and delta (no dividends: dividend-paying options are filtered out)."""

import numpy as np
from scipy.special import ndtr


def _d1(S, K, T, r, sigma):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))


def price(S, K, T, r, sigma, is_call):
    S, K, T, r, sigma = map(np.asarray, (S, K, T, r, sigma))
    d1 = _d1(S, K, T, r, sigma)
    d2 = d1 - sigma * np.sqrt(T)
    disc = K * np.exp(-r * T)
    call = S * ndtr(d1) - disc * ndtr(d2)
    put = disc * ndtr(-d2) - S * ndtr(-d1)
    out = np.where(is_call, call, put)
    expired = T <= 0
    intrinsic = np.where(is_call, np.maximum(S - K, 0), np.maximum(K - S, 0))
    return np.where(expired, intrinsic, out)


def delta(S, K, T, r, sigma, is_call):
    """Call delta in (0, 1), put delta in (-1, 0). At or after expiry: 0 (no hedge needed)."""
    S, K, T, r, sigma = map(np.asarray, (S, K, T, r, sigma))
    d1 = _d1(S, K, T, r, sigma)
    call = ndtr(d1)
    out = np.where(is_call, call, call - 1.0)
    return np.where(T > 0, out, 0.0)
