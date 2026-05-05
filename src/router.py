from collections.abc import Callable

from src.models import ClassifierOutput, UserProfile
from src.nodes import (
    financial_calculator,
    general_query,
    market_research,
    portfolio_query,
    predictive_analysis,
    risk_assessment,
)
from src.nodes.portfolio_health import run as run_portfolio_health


def stub_agent_run(user=None, entities=None, query="", classified=None, **__) -> dict:
    classified_intent = classified.intent if classified else "unknown"
    classified_entities = classified.entities if classified else {}
    classified_agent = classified.agent if classified else "unknown"
    return {
        "intent": classified_intent,
        "entities": classified_entities,
        "agent": classified_agent,
        "message": "This agent is not implemented in this build.",
    }


HANDLERS: dict[str, Callable[..., dict]] = {
    "portfolio_health": run_portfolio_health,
    "portfolio_query": portfolio_query.run,
    "market_research": market_research.run,
    "risk_assessment": risk_assessment.run,
    "predictive_analysis": predictive_analysis.run,
    "financial_calculator": financial_calculator.run,  # Real implementation
    "general_query": general_query.run,
    # Agents not yet fully implemented — return structured stub
    "investment_strategy": stub_agent_run,
    "financial_planning": stub_agent_run,
    "product_recommendation": stub_agent_run,
    "customer_support": stub_agent_run,
}


def route(classified: ClassifierOutput, user_profile: UserProfile | dict, query: str = "") -> dict:
    handler = HANDLERS.get(classified.agent, stub_agent_run)
    return handler(
        user=user_profile,
        entities=classified.entities,
        query=query,
        classified=classified,
    )


async def aroute(classified: ClassifierOutput, user_profile: UserProfile | dict, query: str = "") -> dict:
    return route(classified, user_profile, query)
