from src.models import UserProfile
from src.utils.yahoo_finance import sync_get_prices_bulk


def _as_user(user: UserProfile | dict | None) -> UserProfile | None:
    if user is None:
        return None
    return user if isinstance(user, UserProfile) else UserProfile(**user)


def run(user=None, entities: dict | None = None, query: str = "", classified=None, **__) -> dict:
    profile = _as_user(user)
    entities = entities or getattr(classified, "entities", {}) or {}
    positions = profile.positions if profile else []
    
    tickers = [p.ticker for p in positions]
    live_prices = sync_get_prices_bulk(tickers)
    
    total = 0.0
    weights = []
    currency_exposure: dict[str, float] = {}
    
    # First pass to calculate total value
    for p in positions:
        current_price = live_prices.get(p.ticker)
        if current_price is None:
            current_price = p.avg_cost
        market_value = p.quantity * current_price
        total += market_value
        
    # Second pass for weights
    for p in positions:
        current_price = live_prices.get(p.ticker)
        if current_price is None:
            current_price = p.avg_cost
        market_value = p.quantity * current_price
        
        if total:
            weights.append({"ticker": p.ticker, "weight_pct": round(market_value / total * 100, 2)})
            currency_exposure[p.currency] = currency_exposure.get(p.currency, 0.0) + market_value / total

    top_weight = max((w["weight_pct"] for w in weights), default=0.0)
    scenario_drop = 0.30 if "30%" in query else None
    scenario_loss = round(total * scenario_drop, 2) if scenario_drop else None

    return {
        "agent": "risk_assessment",
        "entities": entities,
        "metrics": {
            "top_holding_weight_pct": top_weight,
            "currency_exposure": {k: round(v * 100, 2) for k, v in currency_exposure.items()},
            "estimated_portfolio_value": round(total, 2),
            "scenario_loss_if_market_drops_30_pct": scenario_loss,
        },
        "observations": [
            "Concentration is calculated using real-time market data.",
            "Beta, volatility, and drawdown need extended historical price data for precise values.",
        ],
        "disclaimer": "Risk metrics are estimates from supplied positions and live prices, and are not investment advice.",
    }


async def arun(*args, **kwargs) -> dict:
    return run(*args, **kwargs)
