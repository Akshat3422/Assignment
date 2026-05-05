import json
import os
import re
from typing import Iterable

from src.models import AgentType, ClassifierOutput, UserProfile
from src.nodes.safety import check as safety_check
from src.prompts import get_classifier_prompt

try:
    from langchain_groq import ChatGroq
except ImportError:
    ChatGroq = None


COMPANY_TICKERS = {
    "apple": "AAPL",
    "aapl": "AAPL",
    "microsoft": "MSFT",
    "microsfot": "MSFT",
    "msft": "MSFT",
    "nvidia": "NVDA",
    "nvda": "NVDA",
    "tesla": "TSLA",
    "tsla": "TSLA",
    "asml": "ASML",
    "asml.as": "ASML.AS",
    "hsbc": "HSBA.L",
    "barclays": "BARC.L",
    "toyota": "7203.T",
    "gold": "GOLD",
    "oil": "USO",
    "amd": "AMD",
    "meta": "META",
    "amazon": "AMZN",
    "amzn": "AMZN",
    "google": "GOOGL",
    "googl": "GOOGL",
}

INDEXES = {
    "s&p 500": "S&P 500",
    "s&p500": "S&P 500",
    "sp 500": "S&P 500",
    "ftse": "FTSE 100",
    "ftse 100": "FTSE 100",
    "nikkei": "NIKKEI 225",
    "nikkei 225": "NIKKEI 225",
    "msci world": "MSCI World",
}

TOPIC_PHRASES = {
    "mutual fund": "mutual fund",
    "compound interest": "compound interest",
    "p/e ratio": "P/E ratio",
    "pe ratio": "P/E ratio",
    "dollar cost averaging": "dollar cost averaging",
    "dca": "DCA",
    "lump-sum": "lump-sum",
    "lump sum": "lump-sum",
    "stocks": "stocks",
    "bonds": "bonds",
    "etf": "ETF",
    "index fund": "index fund",
    "ltcg": "LTCG",
    "capital gains": "LTCG",
    "long-term capital gains": "LTCG",
    "capital gains tax": "LTCG",
    "beta": "beta",
    "max drawdown": "max drawdown",
    "drawdown": "max drawdown",
    "recession": "recession",
    "volatility": "volatility",
    "interest rates": "interest rates",
    "concentration": "concentration",
    "large cap": "large cap",
    "large-cap": "large cap",
    "emerging market": "emerging markets",
    "emerging markets": "emerging markets",
    "world": "world",
    "dividend": "dividend",
    "bond": "bond",
    "low risk": "low risk",
    "login": "login",
    "can't login": "login",
    "cannot login": "login",
    "bank account": "bank account",
    "linked bank": "bank account",
    "transaction history": "transaction history",
    "recurring investment": "recurring investment",
    "didn't go through": "recurring investment",
    "password": "password",
    "base currency": "base currency",
    "withdraw": "withdraw",
    "fx": "FX",
}

AGENT_TYPES = {
    "portfolio_health", "portfolio_query", "market_research", "investment_strategy",
    "financial_planning", "financial_calculator", "risk_assessment", "product_recommendation",
    "predictive_analysis", "customer_support", "general_query"
}

def _history_text(history: list[dict] | None) -> list[str]:
    if not history:
        return []
    turns = []
    for item in history:
        if isinstance(item, dict):
            turns.append(str(item.get("content") or item.get("query") or item.get("user") or ""))
        else:
            turns.append(str(item))
    return [t for t in turns if t]


def _extract_tickers(query: str) -> list[str]:
    q = query.lower()
    found: list[str] = []
    for name, ticker in COMPANY_TICKERS.items():
        if re.search(rf"(?<![a-z0-9.]){re.escape(name)}(?![a-z0-9.])", q):
            found.append(ticker)
    for raw in re.findall(r"\b[A-Z]{1,5}(?:\.[A-Z]{1,3})?\b", query):
        if raw in {"I", "A", "USD", "EUR", "GBP", "JPY", "FIRE", "DCA"}:
            continue
        found.append(raw.upper())
    return list(dict.fromkeys(found))


def _last_tickers(turns: Iterable[str]) -> list[str]:
    tickers: list[str] = []
    for turn in turns:
        for ticker in _extract_tickers(turn):
            if ticker not in tickers:
                tickers.append(ticker)
    return tickers[-2:]


def _extract_amount(query: str) -> float | None:
    q = query.lower().replace(",", "")
    money = re.search(r"(\d+(?:\.\d+)?)\s*([kmb])?\b", q)
    if not money:
        return None
    amount = float(re.sub(r"[^0-9.]", "", money.group(1)))
    suffix = money.group(2)
    if suffix == "k":
        amount *= 1_000
    elif suffix == "m":
        amount *= 1_000_000
    elif suffix == "b":
        amount *= 1_000_000_000
    return amount


def _entities(query: str, history: list[str] | None = None) -> dict:
    q = query.lower()
    entities: dict = {}
    tickers = _extract_tickers(query)
    if not tickers and (any(x in q for x in ("some", "them", "it")) or "how much do i own" in q) and history:
        tickers = _last_tickers(history)
    if tickers:
        entities["tickers"] = tickers

    for key, value in INDEXES.items():
        if key in q:
            entities["index"] = value
            break

    if "today" in q or "right now" in q:
        entities["time_period"] = "today"
    elif "this week" in q:
        entities["time_period"] = "this_week"
    elif "this month" in q:
        entities["time_period"] = "this_month"
    elif "this year" in q:
        entities["time_period"] = "this_year"

    if "6 months" in q or "six months" in q:
        entities["horizon"] = "6_months"
    elif "5 years" in q or "five years" in q:
        entities["horizon"] = "5_years"
    elif "1 year" in q or "a year" in q or "next year" in q:
        entities["horizon"] = "1_year"

    for action in ("rebalance", "hedge", "sell", "buy", "hold"):
        if action in q or (action == "buy" and "buying" in q):
            entities["action"] = action
    if "hold or sell" in q:
        entities["action"] = "sell"

    if "technology" in q or "tech" in q:
        entities["sectors"] = ["technology"]
    elif "energy" in q:
        entities["sectors"] = ["energy"]

    if "retire" in q or "retirement" in q:
        entities["goal"] = "retirement"
    elif "college" in q or "education" in q:
        entities["goal"] = "education"
    elif "house" in q:
        entities["goal"] = "house"
    elif "fire" in q:
        entities["goal"] = "FIRE"
    elif "emergency fund" in q:
        entities["goal"] = "emergency_fund"

    amount = _extract_amount(query)
    if amount is not None:
        entities["amount"] = amount

    rate = re.search(r"(\d+(?:\.\d+)?)\s*%", q)
    if rate:
        entities["rate"] = float(rate.group(1)) / 100

    years = re.search(r"(\d+)\s*years?", q)
    if years:
        entities["period_years"] = int(years.group(1))

    for currency in ("USD", "EUR", "GBP", "JPY"):
        if currency.lower() in q:
            entities["currency"] = currency
            break

    for frequency in ("daily", "weekly", "monthly", "yearly"):
        if frequency in q or (frequency == "monthly" and "a month" in q):
            entities["frequency"] = frequency
            break

    topics = []
    for phrase, topic in TOPIC_PHRASES.items():
        if phrase in q and topic not in topics:
            topics.append(topic)
    if "difference between an etf and an index fund" in q:
        topics = ["ETF", "index fund"]
    if "stocks and bonds" in q:
        topics = ["stocks", "bonds"]
    if topics:
        entities["topics"] = topics

    if "compare them" in q and history:
        entities["tickers"] = _last_tickers(history)
        entities["intent"] = "comparison"
    return entities


def _route(query: str, entities: dict, history: list[str]) -> tuple[str, AgentType]:
    q = query.lower().strip()

    # Greetings and pure gibberish (all lowercase letters only)
    if q in {"hi", "hello", "thanks", "thank you", "thx"}:
        return "general_query", "general_query"

    # Portfolio ownership / count queries
    if any(x in q for x in (
        "how much do i own",
        "how many companies",
        "how many stocks",
        "how many positions",
        "how many holdings",
        "what do i own",
        "what am i invested in",
        "what have i invested in",
        "which companies do i own",
        "which stocks do i hold",
        "list my holdings",
        "show my portfolio",
        "show my holdings",
        "what are my positions",
    )):
        return "portfolio_query", "portfolio_query"

    # Portfolio health
    if any(x in q for x in (
        "my portfolio", "my holdings", "portfolio summary", "health check",
        "well diversified", "beating the market", "concentration risk",
        "my investments", "review my holdings", "review my portfolio",
        "position dragging",
    )):
        if "rebalance my portfolio" in q or "rebalance" in q:
            return "investment_strategy", "investment_strategy"
        if any(x in q for x in ("beta", "drawdown", "volatility", "stress test", "drop 30%", "weakening", "interest rates rise", "single stock")):
            return "risk_assessment", "risk_assessment"
        return "portfolio_health", "portfolio_health"

    # Financial calculator
    if any(x in q for x in ("calculate", "future value", "convert", "mortgage", "compound growth", "long-term capital gains", "capital gains tax")):
        return "financial_calculator", "financial_calculator"
    if re.search(r"\d+\s+(daily|weekly|monthly|yearly).*years?", q) or re.search(r"\d+\s+(daily|weekly|monthly|yearly)\s+for\s+\d+\s+years?", q):
        return "financial_calculator", "financial_calculator"

    # Predictive analysis
    if any(x in q for x in ("where will", "predict", "forecast", "where do you see", "outlook")):
        return "predictive_analysis", "predictive_analysis"

    # Product recommendation — expanded
    if any(x in q for x in (
        "recommend", "which fund", "best low-cost", "bond funds",
        "low risk fund", "which etf tracks", "etf for", "fund for",
        "best.*etf", "best.*fund",
    )):
        return "product_recommendation", "product_recommendation"

    # Financial planning
    if any(x in q for x in ("retire", "retirement", "college fund", "save for a house", "fire plan", "emergency fund", "on track")):
        return "financial_planning", "financial_planning"

    # Investment strategy
    if any(x in q for x in ("should i", "good time to invest", "equity-bond split", "rebalance", "hedge my")):
        return "investment_strategy", "investment_strategy"

    # Risk assessment
    if any(x in q for x in ("downside risk", "beta", "max drawdown", "stress test", "exposed", "volatility", "interest rates rise", "single stock")):
        return "risk_assessment", "risk_assessment"

    # Customer support — expanded
    if any(x in q for x in (
        "login", "can't login", "cannot login", "linked bank", "bank account",
        "transaction history", "didn't go through", "recurring investment",
        "reset my password", "base currency in the app", "withdraw",
        "change my password", "how do i change", "how do i see",
    )):
        return "customer_support", "customer_support"

    # Market research — tickers, indexes, market events
    if entities.get("tickers") or entities.get("index") or "markets today" in q or "eur/usd" in q or "price" in q or "what happened in markets" in q:
        return "market_research", "market_research"

    # Single bare uppercase ticker (e.g. "AAPL", "asml.as") — route to market_research
    if re.fullmatch(r"[a-z]{1,5}(\.[a-z]{1,3})?", q):
        ticker = q.upper()
        # Update entities to include this ticker
        entities.setdefault("tickers", [ticker])
        return "market_research", "market_research"

    # Educational/definitional queries
    if q.startswith(("what is", "what's the difference", "explain", "what does", "what are")):
        return "general_query", "general_query"
    if q.startswith("what about") and entities.get("tickers"):
        return "market_research", "market_research"
    if "compare them" in q:
        return "market_research", "market_research"
    return "general_query", "general_query"


def _call_llm_classifier(query: str, entities: dict, history: list[str]) -> dict:
    if not ChatGroq or not os.environ.get("GROQ_API_KEY"):
        return {}

    try:
        llm = ChatGroq(model="llama3-8b-8192", temperature=0.0)
        prompt = f"""
You are an expert financial intent classifier.
Classify the user's query into exactly one of these agents: {", ".join(AGENT_TYPES)}.
Identify the user's main intent as a short string (e.g., "portfolio_check", "price_query", "calculate_returns").

User Query: {query}
Conversation History: {history}
Extracted Entities: {json.dumps(entities)}

Return ONLY a valid JSON object with EXACTLY two keys: "intent" (string) and "agent" (string).
Do not include markdown blocks or any other text.
"""
        response = llm.invoke(prompt)
        text = response.content.strip()
        
        # Clean markdown formatting if present
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
            
        result = json.loads(text.strip())
        if result.get("agent") in AGENT_TYPES:
            return result
        return {}
    except Exception as e:
        # LLM failure or JSON parse error
        print(f"LLM Classification failed: {e}")
        return {}


def classify(
    query: str,
    user_profile: UserProfile | dict | None = None,
    history: list[dict] | list[str] | None = None,
    llm=None,
) -> ClassifierOutput:
    turns = _history_text(history) if history and isinstance(history[0], dict) else [str(t) for t in (history or [])]
    safety = safety_check(query)
    entities = _entities(query, turns)
    
    # 1. Regex Routing (Baseline)
    regex_intent, regex_agent = _route(query, entities, turns)
    
    # 2. LLM Routing (Hybrid Enhancement)
    llm_result = _call_llm_classifier(query, entities, turns)
    
    # Resolution Strategy: Prefer LLM if it provides a valid agent, otherwise fallback to Regex
    final_intent = llm_result.get("intent", regex_intent)
    final_agent = llm_result.get("agent", regex_agent)
    
    # Exception: if regex gives a very specific non-general answer and LLM defaults to general_query, trust regex
    if final_agent == "general_query" and regex_agent != "general_query":
        final_agent = regex_agent
        final_intent = regex_intent

    return ClassifierOutput(
        intent=final_intent,
        agent=final_agent,
        entities=entities,
        safety_flag=safety.blocked,
    )


async def aclassify(*args, **kwargs) -> ClassifierOutput:
    return classify(*args, **kwargs)


def build_classifier_prompt(user: UserProfile, query: str) -> str:
    return get_classifier_prompt(user, query)
