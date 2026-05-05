from src.utils.yahoo_finance import sync_get_info


def run(user=None, entities: dict | None = None, query: str = "", classified=None, **__) -> dict:
    entities = entities or getattr(classified, "entities", {}) or {}
    tickers = entities.get("tickers", [])
    target = ", ".join(tickers) or entities.get("index") or "portfolio"
    horizon = entities.get("horizon") or "unspecified"
    
    scenario_framework = {
        "downside": "valuation compression or earnings disappointment",
        "base_case": "performance tracks fundamentals and broad market trend",
        "upside": "stronger earnings, sentiment, or macro support",
    }
    
    forecast = "I cannot provide a certain price target. Use scenarios instead: downside, base case, and upside."
    
    if len(tickers) == 1:
        info = sync_get_info(tickers[0])
        if "error" not in info and info.get("current_price"):
            price = info["current_price"]
            low = info.get("52w_low")
            high = info.get("52w_high")
            
            if low and high:
                forecast = f"Current price for {tickers[0].upper()} is ${price}. The 52-week range is ${low} - ${high}. Scenarios are anchored around this range."
                scenario_framework = {
                    "downside": f"Price drops towards 52-week low of ${low} due to valuation compression or earnings disappointment.",
                    "base_case": f"Price stabilizes around current level of ${price} as performance tracks fundamentals.",
                    "upside": f"Price trends towards 52-week high of ${high} driven by stronger earnings or sentiment.",
                }

    return {
        "agent": "predictive_analysis",
        "target": target,
        "horizon": horizon,
        "forecast": forecast,
        "scenario_framework": scenario_framework,
        "disclaimer": "Forecasts are uncertain and are not investment advice. Scenarios powered by live market data.",
    }


async def arun(*args, **kwargs) -> dict:
    return run(*args, **kwargs)
