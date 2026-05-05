import re

from src.prompts import MultiQueryResult, get_multiquery_prompt


def _looks_multi(query: str) -> bool:
    q = query.lower()
    portfolio_owns = "portfolio" in q and ("what should i sell" in q or "should i sell" in q)
    same_market = ("aapl" in q or "apple" in q) and ("ftse" in q or "nikkei" in q)
    if portfolio_owns or same_market:
        return False
    return any(
        marker in q
        for marker in (
            " and recommend",
            " and should i",
            " and what's the future value",
            " and what is the future value",
            " and also tell me",
            ", and recommend",
            " plus recommend",
        )
    )


def split(query: str) -> MultiQueryResult:
    if not _looks_multi(query):
        return MultiQueryResult(is_multi=False, sub_queries=[query])

    parts = re.split(r"\s+and also\s+|\s+and\s+|,\s+and\s+|\s+plus\s+", query, maxsplit=2)
    cleaned = [part.strip(" ?.") for part in parts if part.strip(" ?.")]
    if len(cleaned) <= 1:
        return MultiQueryResult(is_multi=False, sub_queries=[query])
    return MultiQueryResult(is_multi=True, sub_queries=cleaned[:3])


def build_multiquery_prompt(query: str) -> str:
    return get_multiquery_prompt(query)
