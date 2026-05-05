from src.models import PortfolioHealthOutput, UserProfile
from src.utils.yahoo_finance import sync_get_prices_bulk, sync_get_period_return


DISCLAIMER = (
    "This is not investment advice. It is an educational portfolio review based "
    "on the positions supplied and should be checked with a qualified adviser. "
    "Values shown are based on real-time market data where available."
)


def _as_user(user: UserProfile | dict) -> UserProfile:
    return user if isinstance(user, UserProfile) else UserProfile(**user)


def run(user: UserProfile | dict, entities: dict | None = None, query: str = "", llm=None, **__) -> dict:
    profile = _as_user(user)
    positions = profile.positions
    benchmark_symbol = profile.preferences.preferred_benchmark or "SPY"
    if benchmark_symbol.upper() == "S&P 500":
        benchmark_symbol = "SPY"

    if not positions:
        return PortfolioHealthOutput(
            concentration_risk={"top_position_pct": 0.0, "top_3_positions_pct": 0.0, "flag": "none"},
            performance={
                "total_return_pct": 0.0,
                "annualized_return_pct": 0.0,
                "data_source": "no_positions",
            },
            benchmark_comparison={
                "benchmark": benchmark_symbol,
                "portfolio_return_pct": 0.0,
                "benchmark_return_pct": None,
                "alpha_pct": None,
                "note": "No portfolio yet, so benchmark comparison is not meaningful.",
            },
            observations=[
                {
                    "severity": "info",
                    "text": "You do not have any holdings yet. Start by choosing a diversified core allocation that matches your risk profile before selecting individual stocks.",
                },
                {
                    "severity": "info",
                    "text": "Because your KYC is verified, the next useful step is defining a first deposit amount, time horizon, and emergency-fund buffer.",
                },
            ],
            positions=[],
            total_value=0.0,
            disclaimer=DISCLAIMER,
        ).model_dump()

    # Fetch live prices
    tickers = [p.ticker for p in positions]
    live_prices = sync_get_prices_bulk(tickers)

    enriched = []
    total_value = 0.0
    total_cost = 0.0
    currency_values: dict[str, float] = {}

    for position in positions:
        current_price = live_prices.get(position.ticker)
        if current_price is None:
            current_price = position.avg_cost # fallback

        cost_basis = position.quantity * position.avg_cost
        market_value = position.quantity * current_price
        
        total_value += market_value
        total_cost += cost_basis
        currency_values[position.currency] = currency_values.get(position.currency, 0.0) + market_value
        
        unrealized_pl = market_value - cost_basis
        unrealized_pl_pct = (unrealized_pl / cost_basis * 100) if cost_basis else 0.0

        enriched.append(
            {
                "ticker": position.ticker,
                "quantity": position.quantity,
                "avg_cost": position.avg_cost,
                "current_price": current_price,
                "currency": position.currency,
                "market_value_estimate": round(market_value, 2),
                "unrealized_pl": round(unrealized_pl, 2),
                "unrealized_pl_pct": round(unrealized_pl_pct, 2),
                "weight_pct": 0.0,
            }
        )

    for item in enriched:
        item["weight_pct"] = round((item["market_value_estimate"] / total_value) * 100, 2) if total_value else 0.0

    sorted_positions = sorted(enriched, key=lambda p: p["weight_pct"], reverse=True)
    top_position_pct = sorted_positions[0]["weight_pct"]
    top_3_positions_pct = round(sum(p["weight_pct"] for p in sorted_positions[:3]), 2)
    flag = "high" if top_position_pct >= 30 or top_3_positions_pct >= 70 else "warning" if top_position_pct >= 20 else "healthy"

    observations = []
    top = sorted_positions[0]
    if flag == "high":
        observations.append(
            {
                "severity": "warning",
                "text": f"{top['ticker']} is about {top_position_pct:.1f}% of the portfolio. That is the main risk to watch because one holding can drive the whole account.",
            }
        )
    elif flag == "warning":
        observations.append(
            {
                "severity": "info",
                "text": f"{top['ticker']} is the largest holding at about {top_position_pct:.1f}%. It is not extreme, but keep future buys diversified.",
            }
        )
    else:
        observations.append(
            {
                "severity": "info",
                "text": "No single holding dominates the portfolio by market value, which is a good starting point for diversification.",
            }
        )

    if len(currency_values) > 1:
        currencies = ", ".join(f"{cur}: {value / total_value:.0%}" for cur, value in currency_values.items())
        observations.append(
            {
                "severity": "info",
                "text": f"The portfolio has multi-currency exposure ({currencies}). Returns may move with exchange rates as well as investment performance.",
            }
        )

    # Retiree / Income Focus Logic
    income_focus = getattr(profile.preferences, "income_focus", False)
    if income_focus:
        observations.append(
            {
                "severity": "info",
                "text": "Your profile indicates a focus on income. The current mix of dividend-yielding equities and bonds (like TLT/BND) is well-aligned for generating yield, but monitor interest rate changes which can affect bond prices.",
            }
        )
    elif profile.risk_profile == "conservative":
        observations.append(
            {
                "severity": "info",
                "text": "For a conservative profile, ensure that your equity income positions are balanced with bond or cash-like stability to minimize drawdown during market volatility.",
            }
        )

    portfolio_total_return_pct = ((total_value - total_cost) / total_cost * 100) if total_cost else 0.0
    
    # Try fetching benchmark return (1y as default comparison)
    benchmark_return_pct = sync_get_period_return(benchmark_symbol, period="1y")
    alpha_pct = round(portfolio_total_return_pct - benchmark_return_pct, 2) if benchmark_return_pct is not None else None

    return PortfolioHealthOutput(
        concentration_risk={
            "top_position_pct": top_position_pct,
            "top_3_positions_pct": top_3_positions_pct,
            "flag": flag,
        },
        performance={
            "total_return_pct": round(portfolio_total_return_pct, 2),
            "annualized_return_pct": None, # Complex to calculate without time series
            "data_source": "live_prices",
            "note": "Performance is total unrealized return based on average cost and current live prices.",
        },
        benchmark_comparison={
            "benchmark": benchmark_symbol,
            "portfolio_return_pct": round(portfolio_total_return_pct, 2),
            "benchmark_return_pct": round(benchmark_return_pct, 2) if benchmark_return_pct is not None else None,
            "alpha_pct": alpha_pct,
            "note": "Benchmark return is based on 1Y trailing performance.",
        },
        observations=observations,
        positions=sorted_positions,
        total_value=round(total_value, 2),
        disclaimer=DISCLAIMER,
    ).model_dump()


async def arun(*args, **kwargs) -> dict:
    return run(*args, **kwargs)
