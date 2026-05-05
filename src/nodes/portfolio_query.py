from src.models import UserProfile
from src.utils.yahoo_finance import sync_get_prices_bulk


def _as_user(user: UserProfile | dict | None) -> UserProfile | None:
    if user is None:
        return None
    return user if isinstance(user, UserProfile) else UserProfile(**user)


def _is_count_query(query: str) -> bool:
    q = query.lower()
    return any(x in q for x in (
        "how many companies", "how many stocks", "how many positions",
        "how many holdings", "how many", "what do i own",
        "what am i invested in", "what have i invested in",
        "which companies do i own", "which stocks do i hold",
        "list my holdings", "show my holdings", "what are my positions",
    ))


def run(user=None, entities: dict | None = None, query: str = "", classified=None, **__) -> dict:
    profile = _as_user(user)
    entities = entities or getattr(classified, "entities", {}) or {}
    tickers = {t.upper().split(".")[0] for t in entities.get("tickers", [])}
    positions = profile.positions if profile else []

    # If no specific tickers requested and it's a count/list query, show all positions
    filtered_positions = [p for p in positions if not tickers or p.ticker.upper().split(".")[0] in tickers]

    # Fetch live prices
    live_prices = sync_get_prices_bulk([p.ticker for p in filtered_positions])

    matches = []
    total_market_value = 0.0
    for p in filtered_positions:
        current_price = live_prices.get(p.ticker)
        if current_price is None:
            current_price = p.avg_cost

        market_value = p.quantity * current_price
        total_market_value += market_value
        matches.append(
            {
                "ticker": p.ticker,
                "quantity": p.quantity,
                "avg_cost": p.avg_cost,
                "current_price": round(current_price, 2),
                "currency": p.currency,
                "cost_basis_value": round(p.quantity * p.avg_cost, 2),
                "market_value": round(market_value, 2),
            }
        )

    # Build a human-readable summary for count/list style queries
    count = len(matches)
    if _is_count_query(query) and not tickers:
        ticker_list = ", ".join(p["ticker"] for p in matches)
        summary = (
            f"You are currently invested in {count} {'company' if count == 1 else 'companies'}: "
            f"{ticker_list}. "
            f"Your total portfolio market value is approximately "
            f"{profile.base_currency} {total_market_value:,.2f}."
        )
    else:
        summary = f"Found {count} matching position(s) enriched with live market data."

    return {
        "agent": "portfolio_query",
        "entities": entities,
        "positions": matches,
        "count": count,
        "total_market_value": round(total_market_value, 2),
        "summary": summary,
        "message": summary,
    }


async def arun(*args, **kwargs) -> dict:
    return run(*args, **kwargs)
