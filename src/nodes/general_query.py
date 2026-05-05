DEFINITIONS = {
    "mutual fund": "A mutual fund pools money from investors to buy a managed basket of securities.",
    "compound interest": "Compound interest means returns earn returns over time.",
    "ETF": "An ETF is an exchange-traded fund, usually a basket of securities that trades like a stock.",
    "index fund": "An index fund tries to track a market index instead of picking securities actively.",
    "P/E ratio": "The price-to-earnings ratio compares a company's share price with its earnings per share.",
    "dollar cost averaging": "Dollar cost averaging invests a fixed amount on a schedule to reduce timing risk.",
    "stocks": "Stocks represent ownership in companies.",
    "bonds": "Bonds are loans to issuers that usually pay interest and return principal at maturity.",
}


def run(user=None, entities: dict | None = None, query: str = "", classified=None, **__) -> dict:
    entities = entities or getattr(classified, "entities", {}) or {}
    topics = entities.get("topics", [])
    explanations = []
    for topic in topics:
        explanations.append({"topic": topic, "explanation": DEFINITIONS.get(topic, f"{topic} is a finance concept worth reviewing in context.")})
    if not explanations:
        explanations.append({"topic": "general", "explanation": "I can help with portfolio health, market research, planning, calculations, risk, and app-support questions."})
    return {
        "agent": "general_query",
        "entities": entities,
        "explanations": explanations,
        "disclaimer": "Educational information only.",
    }


async def arun(*args, **kwargs) -> dict:
    return run(*args, **kwargs)
