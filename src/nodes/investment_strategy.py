from src.models import UserProfile


def _as_user(user: UserProfile | dict | None) -> UserProfile | None:
    if user is None:
        return None
    return user if isinstance(user, UserProfile) else UserProfile(**user)


def run(user=None, entities: dict | None = None, query: str = "", classified=None, **__) -> dict:
    profile = _as_user(user)
    entities = entities or getattr(classified, "entities", {}) or {}
    action = entities.get("action")
    tickers = entities.get("tickers", [])
    risk = (profile.risk_profile if profile else "unknown") or "unknown"

    guidance = "Keep position sizing aligned with your plan and avoid making the whole decision from one headline."
    if action == "buy":
        guidance = "Before adding, check whether this increases concentration and whether a diversified fund would meet the same goal."
    elif action == "sell":
        guidance = "Before selling, separate thesis change, risk reduction, taxes, and rebalancing needs."
    elif action == "rebalance":
        guidance = "Rebalancing should start from target weights, then trim overweight areas and add to underweight areas."
    elif action == "hedge":
        guidance = "Hedging can reduce one risk while adding cost and complexity; size it against the exposure you actually have."

    return {
        "agent": "investment_strategy",
        "entities": entities,
        "risk_profile": risk,
        "tickers": tickers,
        "action": action,
        "guidance": guidance,
        "suggested_checks": ["concentration", "time horizon", "tax impact", "cash buffer"],
        "disclaimer": "This is educational strategy guidance, not a personalized trade instruction.",
    }


async def arun(*args, **kwargs) -> dict:
    return run(*args, **kwargs)
