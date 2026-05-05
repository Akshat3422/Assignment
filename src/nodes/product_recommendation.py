from src.models import UserProfile


def _as_user(user: UserProfile | dict | None) -> UserProfile | None:
    if user is None:
        return None
    return user if isinstance(user, UserProfile) else UserProfile(**user)


def run(user=None, entities: dict | None = None, query: str = "", classified=None, **__) -> dict:
    profile = _as_user(user)
    entities = entities or getattr(classified, "entities", {}) or {}
    topics = [t.lower() for t in entities.get("topics", [])]
    risk = (profile.risk_profile if profile else "moderate") or "moderate"

    products = []
    if "bond" in topics or risk == "conservative":
        products.append({"type": "bond ETF", "example": "broad investment-grade bond fund"})
    if "dividend" in topics:
        products.append({"type": "dividend ETF", "example": "diversified dividend equity fund"})
    if "emerging markets" in topics:
        products.append({"type": "emerging markets ETF", "example": "broad emerging-market equity fund"})
    if "world" in topics or "index fund" in topics:
        products.append({"type": "global index fund", "example": "low-cost MSCI World style fund"})
    if not products:
        products.append({"type": "core diversified ETF", "example": "broad-market equity or balanced fund"})

    return {
        "agent": "product_recommendation",
        "entities": entities,
        "risk_profile": risk,
        "products": products,
        "selection_rules": ["low cost", "broad diversification", "fits risk profile", "sufficient liquidity"],
        "disclaimer": "Examples are product categories, not a recommendation to buy a specific security.",
    }


async def arun(*args, **kwargs) -> dict:
    return run(*args, **kwargs)
