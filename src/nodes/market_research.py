from src.utils.yahoo_finance import sync_get_info


def run(user=None, entities: dict | None = None, query: str = "", classified=None, **__) -> dict:
    entities = entities or getattr(classified, "entities", {}) or {}
    tickers = entities.get("tickers", [])
    index = entities.get("index")
    topics = entities.get("topics", [])

    instruments = tickers or ([index] if index else [])
    
    market_data = {}
    for instrument in instruments:
        info = sync_get_info(instrument)
        if "error" not in info:
            market_data[instrument.upper()] = {
                "name": info.get("name"),
                "current_price": info.get("current_price"),
                "day_change_pct": info.get("day_change_pct"),
                "52w_high": info.get("52w_high"),
                "52w_low": info.get("52w_low"),
                "pe_ratio": info.get("pe_ratio"),
                "dividend_yield": info.get("dividend_yield"),
            }
        else:
            market_data[instrument.upper()] = {"error": "Data unavailable"}
            
    return {
        "agent": "market_research",
        "query": query,
        "entities": entities,
        "instruments": instruments,
        "summary": (
            f"Research request recognized for {', '.join(instruments)}."
            if instruments
            else "Broad market research request recognized."
        ),
        "topics": topics,
        "data_status": "live_data",
        "market_data": market_data,
        "disclaimer": "This is educational market context, not investment advice. Powered by live Yahoo Finance data.",
    }


async def arun(*args, **kwargs) -> dict:
    return run(*args, **kwargs)
