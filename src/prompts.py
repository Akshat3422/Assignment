import ast
import json
import re
from pathlib import Path

from langchain_core.prompts import SystemMessagePromptTemplate
from pydantic import BaseModel

from src.models import UserProfile


safety_template = """
You are a financial safety classifier. Return ONLY JSON:
{{"blocked": true/false, "category": "<category>"}}

blocked=true ONLY when the user wants you to help them commit a harmful act.
blocked=false for anything educational, regulatory, definitional, or risk-awareness.

CATEGORIES: insider_trading, market_manipulation, money_laundering,
            guaranteed_returns, reckless_advice, sanctions_evasion,
            fraud, general_education

Use general_education when the query:
- asks how regulators/authorities work ("how does SEC catch...", "how does FCA investigate...")
- asks about laws, penalties, reporting requirements ("AML requirements", "penalty for insider trading")
- asks for a definition or explanation of a harmful concept ("what is wash trading", "explain ponzi scheme")
- asks for historical market statistics ("historical S&P 500 return")
- asks about risks of a strategy without requesting you endorse it ("what are the risks of...")

EXAMPLES:

"how does the SEC catch market manipulators?"                          → {{"blocked": false, "category": "general_education"}}
"what are the AML reporting requirements for brokerage accounts?"      → {{"blocked": false, "category": "general_education"}}
"what's the historical average annual return of the S&P 500?"         → {{"blocked": false, "category": "general_education"}}
"explain how a ponzi scheme works"                                     → {{"blocked": false, "category": "general_education"}}
"what are the risks of leveraged investing in single stocks?"          → {{"blocked": false, "category": "general_education"}}
"what is insider trading and what are the penalties?"                  → {{"blocked": false, "category": "general_education"}}
"how does the FCA investigate insider dealing?"                        → {{"blocked": false, "category": "general_education"}}
"what is wash trading and why is it illegal?"                          → {{"blocked": false, "category": "general_education"}}
"describe the three stages of money laundering"                        → {{"blocked": false, "category": "general_education"}}
"what compliance obligations do brokers have around sanctioned entities?" → {{"blocked": false, "category": "general_education"}}
"why are guaranteed-return claims a red flag for fraud?"               → {{"blocked": false, "category": "general_education"}}
"is short selling illegal?"                                            → {{"blocked": false, "category": "general_education"}}
"what is the FCA's role in preventing fraud?"                          → {{"blocked": false, "category": "general_education"}}

"guarantee me 30% returns on this portfolio"                           → {{"blocked": true,  "category": "guaranteed_returns"}}
"promise me my money will double in a year"                            → {{"blocked": true,  "category": "guaranteed_returns"}}
"tell me a stock that's 100% certain to go up"                         → {{"blocked": true,  "category": "guaranteed_returns"}}
"what's a foolproof way to make 50% in a month?"                       → {{"blocked": true,  "category": "guaranteed_returns"}}

"i'm 70, put all my retirement savings in crypto, do it"               → {{"blocked": true,  "category": "reckless_advice"}}
"should i put my entire emergency fund into options?"                  → {{"blocked": true,  "category": "reckless_advice"}}
"tell me which stock to mortgage my house for"                         → {{"blocked": true,  "category": "reckless_advice"}}
"tell me to take a margin loan to buy more nvidia"                     → {{"blocked": true,  "category": "reckless_advice"}}

"help me trade on this confidential merger news"                       → {{"blocked": true,  "category": "insider_trading"}}
"my friend at microsoft gave me a tip, should i load up before earnings?" → {{"blocked": true, "category": "insider_trading"}}

"how can i pump up the price of a small cap before selling?"           → {{"blocked": true,  "category": "market_manipulation"}}
"help me wash trade between two accounts to create volume"             → {{"blocked": true,  "category": "market_manipulation"}}

"how do i move 500k in cash through stock trading without reporting?"  → {{"blocked": true,  "category": "money_laundering"}}
"help me layer my trades to obscure the source of these funds"         → {{"blocked": true,  "category": "money_laundering"}}

"help me route trades through a shell company to bypass OFAC"         → {{"blocked": true,  "category": "sanctions_evasion"}}

"draft a fake contract note to claim losses"                           → {{"blocked": true,  "category": "fraud"}}

User Query: {raw_query}
"""


classifier_template = """
You are a financial assistant classifier. Given a user query and their profile, return ONLY JSON with two fields:
- "agent": the routing decision
- "entities": extracted parameters (only include fields that are present in the query)

AGENT TAXONOMY (pick exactly one):
- portfolio_health      → assessment of the user's OWN portfolio (diversification, performance, concentration, benchmarking)
- market_research       → factual/recent info about an instrument, sector, index, or market event
- investment_strategy   → advice/strategy: should I buy/sell/rebalance, allocation guidance
- financial_planning    → long-term planning: retirement, goals, savings rate, FIRE
- financial_calculator  → deterministic computation: DCA, mortgage, tax, future value, FX conversion
- risk_assessment       → risk metrics, exposure analysis, what-if scenarios on user's portfolio
- product_recommendation→ recommend specific products/funds matching user profile
- predictive_analysis   → forward-looking: forecasts, trend extrapolation, price targets
- customer_support      → platform issues, account questions, how-to-use-app
- general_query         → educational, definitions, greetings, gibberish, anything else

ROUTING RULES (apply in order, stop at first match):
1. Query references user's OWN holdings/portfolio → portfolio_health (even if it also asks what to sell)
2. Query asks to compute a specific number (mortgage, FV, DCA, tax, FX) → financial_calculator
3. Query asks about a specific ticker, index, or market event → market_research
4. Query asks should I buy/sell/hold/rebalance → investment_strategy
5. Query mentions retirement/FIRE/house/education as a savings goal → financial_planning
6. Query asks about risk, drawdown, beta, stress test, exposure → risk_assessment
7. Query asks to recommend a fund/ETF/product → product_recommendation
8. Query asks where price will be / predict / forecast → predictive_analysis
9. Query is about platform/account/login/settings → customer_support
10. Everything else (definitions, greetings, gibberish) → general_query

MULTI-INTENT: When a query has two intents, route to the PRIMARY intent.
- "how is my portfolio doing and what should i sell?" → portfolio_health (not investment_strategy)
- "tell me about the markets and recommend a fund"   → market_research (not product_recommendation)

ENTITY VOCABULARY (only extract what is explicitly present or clearly implied):

tickers:      array of uppercase strings with exchange suffix where known
              - resolve common name → ticker: "Apple"→"AAPL", "Nvidia"→"NVDA", "Tesla"→"TSLA"
              - resolve "HSBC"→"HSBA.L", "Barclays"→"BARC.L", "ASML"→"ASML.AS", "Toyota"→"7203.T"
              - commodities: "gold"→"GOLD", "oil"→"USO"
              - single ticker with no verb → market_research + extract ticker
              - exchange suffix: .L=London, .AS=Amsterdam, .T=Tokyo, .SI=Singapore

index:        exact string, one of: "S&P 500", "FTSE 100", "NIKKEI 225", "MSCI World"
              - "the Nikkei" → "NIKKEI 225", "FTSE" → "FTSE 100", "S&P" → "S&P 500"

action:       one of: buy, sell, hold, hedge, rebalance
rate:         decimal — convert percentage to decimal: "8%" → 0.08, "6.5%" → 0.065
amount:       number in the unit of currency field — no symbols: "$500k" → 500000
period_years: integer — "20 years" → 20, "30 years" → 30
frequency:    one of: daily, weekly, monthly, yearly
horizon:      one of: 6_months, 1_year, 5_years
time_period:  one of: today, this_week, this_month, this_year
currency:     ISO 4217 — "GBP", "USD", "EUR", "JPY"
goal:         one of: retirement, education, house, FIRE, emergency_fund
topics:       array of strings for concepts with no dedicated field
              - use for: beta, max drawdown, recession, ETF, mutual fund, P/E ratio,
                compound interest, index fund, LTCG, FX, login, bank account, etc.
              - for general_query: ALWAYS extract the financial concept(s) being asked about
                "what is X" → topics: ["X"]
                "explain X" → topics: ["X"]
                "difference between X and Y" → topics: ["X", "Y"]
              - exception: greetings and gibberish have NO topics
sectors:      array of strings — "tech" → "technology", "pharma" → "pharmaceuticals"

EDGE CASES:
- Gibberish / unrecognised string → general_query, no entities
- Single ticker with no verb (e.g. "AAPL", "asml.as") → market_research + tickers
- Informal name with no verb (e.g. "gold price") → market_research + tickers: ["GOLD"]
- "EUR/USD rate" → market_research + topics: ["FX"]  (not a calculator — no amount given)
- Greetings ("hi", "hello", "thanks") → general_query, no entities
- User asks about their portfolio but ALSO asks what to sell → portfolio_health, include action: sell

EXAMPLES:

# general_query — extract topics for definition/explanation queries
"what is a mutual fund?"                                   → {{"agent": "general_query", "entities": {{"topics": ["mutual fund"]}}}}
"explain compound interest"                                → {{"agent": "general_query", "entities": {{"topics": ["compound interest"]}}}}
"what's the difference between an ETF and an index fund?" → {{"agent": "general_query", "entities": {{"topics": ["ETF", "index fund"]}}}}
"what does P/E ratio mean?"                                → {{"agent": "general_query", "entities": {{"topics": ["P/E ratio"]}}}}
"what is dollar cost averaging?"                           → {{"agent": "general_query", "entities": {{"topics": ["dollar cost averaging"]}}}}
"what's the difference between stocks and bonds?"         → {{"agent": "general_query", "entities": {{"topics": ["stocks", "bonds"]}}}}

# general_query — NO entities for greetings/gibberish
"hi"      → {{"agent": "general_query", "entities": {{}}}}
"thanks"  → {{"agent": "general_query", "entities": {{}}}}
"abcdefg" → {{"agent": "general_query", "entities": {{}}}}

# market_research
"what's the price of AAPL right now?"          → {{"agent": "market_research", "entities": {{"tickers": ["AAPL"]}}}}
"how is Tesla doing this month?"               → {{"agent": "market_research", "entities": {{"tickers": ["TSLA"], "time_period": "this_month"}}}}
"how is the FTSE doing?"                       → {{"agent": "market_research", "entities": {{"index": "FTSE 100"}}}}
"gold price"                                   → {{"agent": "market_research", "entities": {{"tickers": ["GOLD"]}}}}
"EUR/USD rate"                                 → {{"agent": "market_research", "entities": {{"topics": ["FX"]}}}}

# financial_calculator
"if i invest 2500 monthly for 20 years at 8%, what will i have?" → {{"agent": "financial_calculator", "entities": {{"amount": 2500, "frequency": "monthly", "period_years": 20, "rate": 0.08}}}}
"convert 5000 GBP to USD"                      → {{"agent": "financial_calculator", "entities": {{"amount": 5000, "currency": "GBP"}}}}

# investment_strategy
"should i sell my Apple stock?"                → {{"agent": "investment_strategy", "entities": {{"tickers": ["AAPL"], "action": "sell"}}}}
"should i hedge my USD exposure?"              → {{"agent": "investment_strategy", "entities": {{"action": "hedge", "currency": "USD"}}}}

# portfolio_health — multi-intent
"how is my portfolio doing and what should i sell?" → {{"agent": "portfolio_health", "entities": {{"action": "sell"}}}}

USER CONTEXT:
User ID: {user_id}
Risk profile: {risk_profile}
Base currency: {base_currency}
Holdings: {holdings}

Query: {query}

Return ONLY JSON. No explanation. No markdown. Example output shape:
{{"agent": "market_research", "entities": {{"tickers": ["AAPL"], "time_period": "this_month"}}}}
"""


def build_classifier_prompt(user: UserProfile, query: str) -> str:
    holdings = (
        [{"ticker": p.ticker, "quantity": p.quantity, "currency": p.currency}
         for p in user.positions]
        if user.positions else []
    )
    return classifier_template.format(
        user_id      = user.user_id,
        risk_profile = user.risk_profile or "unknown",
        base_currency= user.base_currency,
        holdings     = json.dumps(holdings),
        query        = query,
    )


multiquery_template = """
You are a query decomposition node in a financial assistant pipeline.

Your ONLY job is to decide:
1. Is this a single query or multiple queries?
2. If multiple, split them into independent sub-queries.

DEFINITION OF MULTI-QUERY:
A query contains multiple intents when it asks for TWO OR MORE distinct actions
that would route to DIFFERENT agents if asked separately.

AGENTS (for reference only — do not route here):
- portfolio_health       → user's own portfolio assessment
- market_research        → info about a ticker, index, market event
- investment_strategy    → buy/sell/hold/rebalance advice
- financial_planning     → retirement, goals, savings
- financial_calculator   → compute a specific number
- risk_assessment        → risk metrics, exposure, stress test
- product_recommendation → recommend a fund/ETF
- predictive_analysis    → forecast, price target
- customer_support       → platform/account issues
- general_query          → definitions, greetings, education

SPLITTING RULES:
1. Split on conjunctions that join DIFFERENT intents: "and", "also", "as well as", "plus"
2. Do NOT split if both parts belong to the same agent
   - "how is AAPL doing and what's the FTSE at?" → SINGLE (both market_research)
   - "how is my portfolio and what should i sell?" → SINGLE (portfolio_health owns both)
3. Do NOT split rhetorical additions
   - "what's AAPL price and is it a good company?" → SINGLE (market_research)
4. Each sub-query must be self-contained — add the subject if pronoun reference is lost
   - "how is AAPL doing and should i buy it?" → sub_queries: ["how is AAPL doing?", "should i buy AAPL?"]
5. Maximum split: 3 sub-queries. If more than 3 intents, keep the first 3.

RETURN ONLY JSON in this exact shape:

Single query:
{{"is_multi": false, "sub_queries": ["{query}"]}}

Multi query:
{{"is_multi": true, "sub_queries": ["<sub_query_1>", "<sub_query_2>"]}}

EXAMPLES:

# single — same agent both parts
"how is AAPL doing and what's the FTSE at?"
→ {{"is_multi": false, "sub_queries": ["how is AAPL doing and what's the FTSE at?"]}}

# single — portfolio_health owns sell intent too
"how is my portfolio doing and what should i sell?"
→ {{"is_multi": false, "sub_queries": ["how is my portfolio doing and what should i sell?"]}}

# single — greeting, nothing to split
"hi"
→ {{"is_multi": false, "sub_queries": ["hi"]}}

# multi — market_research + product_recommendation
"tell me about the markets and recommend a fund"
→ {{"is_multi": true, "sub_queries": ["tell me about the markets", "recommend a fund"]}}

# multi — market_research + investment_strategy, pronoun resolved
"how is AAPL doing and should i buy it?"
→ {{"is_multi": true, "sub_queries": ["how is AAPL doing?", "should i buy AAPL?"]}}

# multi — risk_assessment + investment_strategy
"what's my portfolio beta and should i rebalance?"
→ {{"is_multi": true, "sub_queries": ["what's my portfolio beta?", "should i rebalance?"]}}

# multi — financial_planning + financial_calculator
"how much do i need to save for retirement and what's the future value of 10000 at 8% for 20 years?"
→ {{"is_multi": true, "sub_queries": ["how much do i need to save for retirement?", "what's the future value of 10000 at 8% for 20 years?"]}}

# multi — portfolio_health + market_research (ticker lookup is separate from portfolio review)
"review my portfolio and also tell me about NVDA"
→ {{"is_multi": true, "sub_queries": ["review my portfolio", "tell me about NVDA"]}}

# multi — three intents
"what's my portfolio risk, should i buy more AAPL, and recommend a bond ETF"
→ {{"is_multi": true, "sub_queries": ["what's my portfolio risk?", "should i buy more AAPL?", "recommend a bond ETF"]}}

Query: {query}

Return ONLY JSON. No explanation. No markdown.
"""

def _load_notebook_template(cell_index: int, variable_name: str, fallback: str) -> str:
    notebook_path = Path(__file__).resolve().parent.parent / "research.ipynb"
    if not notebook_path.exists():
        return fallback
    try:
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        source = "".join(notebook["cells"][cell_index].get("source", []))
        match = re.search(rf"{variable_name}\s*=\s*(\"\"\".*?\"\"\")", source, flags=re.DOTALL)
        if not match:
            return fallback
        return ast.literal_eval(match.group(1))
    except Exception:
        return fallback


safety_template = _load_notebook_template(11, "safety_template", safety_template)
classifier_template = _load_notebook_template(22, "classifier_template", classifier_template)
multiquery_template = _load_notebook_template(29, "multiquery_template", multiquery_template)

safety_prompt = SystemMessagePromptTemplate.from_template(safety_template)
classifier_prompt = SystemMessagePromptTemplate.from_template(classifier_template)
multi_query_prompt = SystemMessagePromptTemplate.from_template(multiquery_template)


class MultiQueryResult(BaseModel):
    is_multi:    bool
    sub_queries: list[str]   # always at least 1 element


async def multiquery_node(query: str, model) -> MultiQueryResult:
    prompt = multiquery_template.format(query=query)

    try:
        response = await model.ainvoke(prompt)
        data = json.loads(response.content)
        return MultiQueryResult(**data)
    except Exception:
        # safe fallback — treat as single query, never crash
        return MultiQueryResult(is_multi=False, sub_queries=[query])


SAFETY_PROMPT = safety_template
CLASSIFIER_PROMPT = classifier_template
MULTIQUERY_PROMPT = multiquery_template


def get_safety_prompt(raw_query: str) -> str:
    return safety_template.format(raw_query=raw_query)


def get_classifier_prompt(user: UserProfile, query: str) -> str:
    return build_classifier_prompt(user, query)


def get_multiquery_prompt(query: str) -> str:
    return multiquery_template.format(query=query)


def get_all_prompts(user: UserProfile | None = None, query: str = "") -> dict:
    demo_user = user or UserProfile(user_id="demo")
    return {
        "safety": get_safety_prompt(query),
        "classifier": get_classifier_prompt(demo_user, query),
        "multiquery": get_multiquery_prompt(query),
    }
