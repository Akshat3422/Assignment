"""
src/utils/yahoo_finance.py
--------------------------
Thin async-friendly wrapper around yfinance for real-time market data.

All public functions are safe to call with missing / bad tickers — they
return None rather than raising so callers can degrade gracefully.

Rate-limit strategy:
  - Individual fast_info calls instead of bulk yf.download() — much less
    aggressive and rarely triggers YFRateLimitError.
  - A simple TTL cache (default 60 s) prevents re-hitting the API when the
    same ticker is requested multiple times within a short window.
  - INTER_CALL_DELAY_SECONDS sleep between individual calls in bulk fetches.
"""

from __future__ import annotations

import asyncio
import time
from typing import Optional

import yfinance as yf


# ---------------------------------------------------------------------------
# Rate-limit / cache configuration — tune to taste
# ---------------------------------------------------------------------------

# Seconds between individual ticker calls inside sync_get_prices_bulk
INTER_CALL_DELAY_SECONDS: float = 0.3

# How long (seconds) to cache a price before re-fetching from Yahoo
CACHE_TTL_SECONDS: float = 60.0

# Simple in-memory TTL price cache: {symbol: (price, timestamp)}
_price_cache: dict[str, tuple[Optional[float], float]] = {}
_info_cache: dict[str, tuple[dict, float]] = {}


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _ticker_obj(symbol: str) -> yf.Ticker:
    return yf.Ticker(symbol.upper())


def _safe_float(value) -> Optional[float]:
    try:
        v = float(value)
        return None if (v != v) else v  # NaN guard
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Single-ticker helpers (sync) with TTL caching
# ---------------------------------------------------------------------------

def _fetch_price(symbol: str) -> Optional[float]:
    """Fetch the latest price using a 3-tier fallback (fast_info -> history -> info)."""
    sym = symbol.upper()

    # Check cache first
    cached = _price_cache.get(sym)
    if cached and (time.time() - cached[1]) < CACHE_TTL_SECONDS:
        return cached[0]

    price: Optional[float] = None
    ticker = _ticker_obj(sym)

    # Tier 1: fast_info (Fastest)
    try:
        fast = ticker.fast_info
        price = _safe_float(fast.get("last_price") or fast.get("lastPrice"))
        if price is None:
            price = _safe_float(fast.get("previous_close") or fast.get("previousClose"))
    except Exception:
        pass

    # Tier 2: history(period="1d") (Very reliable for latest price)
    if price is None:
        try:
            hist = ticker.history(period="1d")
            if not hist.empty:
                price = _safe_float(hist["Close"].iloc[-1])
        except Exception:
            pass

    # Tier 3: .info (Comprehensive but heavy)
    if price is None:
        try:
            info = ticker.info
            price = _safe_float(
                info.get("regularMarketPrice") or info.get("currentPrice") or info.get("price")
            )
        except Exception:
            pass

    _price_cache[sym] = (price, time.time())
    return price


def _fetch_info(symbol: str) -> dict:
    """Return a curated subset of yfinance .info for *symbol*."""
    sym = symbol.upper()

    # Check cache first
    cached = _info_cache.get(sym)
    if cached and (time.time() - cached[1]) < CACHE_TTL_SECONDS:
        return cached[0]

    try:
        raw = _ticker_obj(sym).info
        result = {
            "symbol": sym,
            "name": raw.get("shortName") or raw.get("longName", sym),
            "current_price": _safe_float(
                raw.get("regularMarketPrice") or raw.get("currentPrice")
            ),
            "previous_close": _safe_float(raw.get("regularMarketPreviousClose")),
            "day_change_pct": _safe_float(raw.get("regularMarketChangePercent")),
            "52w_high": _safe_float(raw.get("fiftyTwoWeekHigh")),
            "52w_low": _safe_float(raw.get("fiftyTwoWeekLow")),
            "market_cap": raw.get("marketCap"),
            "pe_ratio": _safe_float(raw.get("trailingPE")),
            "forward_pe": _safe_float(raw.get("forwardPE")),
            "beta": _safe_float(raw.get("beta")),
            "dividend_yield": _safe_float(raw.get("dividendYield")),
            "sector": raw.get("sector"),
            "currency": raw.get("currency", "USD"),
            "exchange": raw.get("exchange"),
        }
    except Exception:
        result = {"symbol": sym, "error": "data_unavailable"}

    _info_cache[sym] = (result, time.time())
    return result


def _fetch_period_return(symbol: str, period: str = "1y") -> Optional[float]:
    """Return total price return (%) for *symbol* over *period*."""
    try:
        hist = _ticker_obj(symbol).history(period=period, auto_adjust=True)
        if hist.empty or len(hist) < 2:
            return None
        start = hist["Close"].iloc[0]
        end = hist["Close"].iloc[-1]
        if not start:
            return None
        return _safe_float((end - start) / start * 100)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Bulk fetcher — individual calls + inter-call delay to avoid rate limits
# ---------------------------------------------------------------------------

def _fetch_prices_bulk(symbols: list[str]) -> dict[str, Optional[float]]:
    """
    Fetch prices for multiple symbols using individual fast_info calls with
    a short delay between each one. Cached prices (< CACHE_TTL_SECONDS old)
    are returned immediately without an API call.
    """
    if not symbols:
        return {}

    result: dict[str, Optional[float]] = {}
    for idx, sym in enumerate(symbols):
        sym_upper = sym.upper()

        # If cache is still fresh, skip the API call entirely
        cached = _price_cache.get(sym_upper)
        if cached and (time.time() - cached[1]) < CACHE_TTL_SECONDS:
            result[sym_upper] = cached[0]
            continue

        result[sym_upper] = _fetch_price(sym_upper)

        # Throttle between calls (skip after last symbol)
        if idx < len(symbols) - 1:
            time.sleep(INTER_CALL_DELAY_SECONDS)

    return result


# ---------------------------------------------------------------------------
# Async public API
# ---------------------------------------------------------------------------

async def get_price(symbol: str) -> Optional[float]:
    """Async: fetch live price for one symbol."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _fetch_price, symbol)


async def get_info(symbol: str) -> dict:
    """Async: fetch full curated info dict for one symbol."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _fetch_info, symbol)


async def get_prices_bulk(symbols: list[str]) -> dict[str, Optional[float]]:
    """Async: fetch live prices with caching and rate-limit throttling."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _fetch_prices_bulk, symbols)


async def get_period_return(symbol: str, period: str = "1y") -> Optional[float]:
    """Async: get total % return over *period* for *symbol*."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _fetch_period_return, symbol, period)


# ---------------------------------------------------------------------------
# Sync wrappers (for nodes that call run() instead of arun())
# ---------------------------------------------------------------------------

def sync_get_prices_bulk(symbols: list[str]) -> dict[str, Optional[float]]:
    return _fetch_prices_bulk(symbols)


def sync_get_info(symbol: str) -> dict:
    return _fetch_info(symbol)


def sync_get_period_return(symbol: str, period: str = "1y") -> Optional[float]:
    return _fetch_period_return(symbol, period)
