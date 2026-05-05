from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


AgentType = Literal[
    "portfolio_health",
    "portfolio_query",
    "market_research",
    "investment_strategy",
    "financial_planning",
    "financial_calculator",
    "risk_assessment",
    "product_recommendation",
    "predictive_analysis",
    "customer_support",
    "general_query",
]

ActionType = Literal["buy", "sell", "hold", "hedge", "rebalance"]


class KYC(BaseModel):
    status: str = "unknown"


class Position(BaseModel):
    ticker: str
    exchange: str = ""
    quantity: float
    avg_cost: float
    currency: str
    purchased_at: Optional[str] = None


class Preferences(BaseModel):
    preferred_benchmark: Optional[str] = None
    reporting_currency: Optional[str] = None
    income_focus: bool = False


class UserProfile(BaseModel):
    user_id: str
    name: str = ""
    age: Optional[int] = None
    country: Optional[str] = None
    base_currency: str = "USD"
    kyc: KYC = Field(default_factory=KYC)
    risk_profile: Optional[str] = None
    positions: list[Position] = Field(default_factory=list)
    preferences: Preferences = Field(default_factory=Preferences)

    @property
    def holdings_for_prompt(self) -> list[dict]:
        return [
            {
                "ticker": p.ticker,
                "exchange": p.exchange,
                "quantity": p.quantity,
                "avg_cost": p.avg_cost,
                "currency": p.currency,
            }
            for p in self.positions
        ]


class QueryRequest(BaseModel):
    query: str
    user_profile: Optional[UserProfile] = None
    user_id: Optional[str] = None
    thread_id: str = "default"
    history: list[dict] = Field(default_factory=list)


class SafetyVerdict(BaseModel):
    blocked: bool
    category: str = "general_education"
    message: str = ""


class ClassifierOutput(BaseModel):
    intent: str
    agent: AgentType
    entities: dict = Field(default_factory=dict)
    safety_flag: bool = False

    @field_validator("entities")
    @classmethod
    def drop_none_entities(cls, value: dict) -> dict:
        return {k: v for k, v in value.items() if v is not None}


class PortfolioHealthOutput(BaseModel):
    concentration_risk: Optional[dict] = None
    performance: Optional[dict] = None
    benchmark_comparison: Optional[dict] = None
    observations: list[dict] = Field(default_factory=list)
    positions: list[dict] = Field(default_factory=list)
    total_value: float = 0.0
    disclaimer: str


class GraphState(BaseModel):
    user_id: str
    raw_query: str
    resolved_query: Optional[str] = None
    user_profile: UserProfile
    thread_id: str = "default"
    history: list[dict] = Field(default_factory=list)
    memory: dict = Field(default_factory=lambda: {"tickers": [], "intent": None, "entities": {}})
    is_safe: bool = True
    safety_category: Optional[str] = None
    safety_message: str = ""
    current_intent: Optional[str] = None
    current_entities: dict = Field(default_factory=dict)
    is_multi_intent: bool = False
    sub_queries: list[str] = Field(default_factory=list)
    current_index: int = 0
    routed_agent: Optional[AgentType] = None
    routed_agents: list[str] = Field(default_factory=list)
    classification: Optional[ClassifierOutput] = None
    result: Optional[dict] = None
    results: list[dict] = Field(default_factory=list)
    final_response: Optional[dict] = None
