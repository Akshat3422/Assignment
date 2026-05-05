from src.models import UserProfile


def _as_user(user: UserProfile | dict | None) -> UserProfile | None:
    if user is None:
        return None
    return user if isinstance(user, UserProfile) else UserProfile(**user)


def run(user=None, entities: dict | None = None, query: str = "", classified=None, **__) -> dict:
    profile = _as_user(user)
    entities = entities or getattr(classified, "entities", {}) or {}
    goal = entities.get("goal") or "financial_goal"
    amount = entities.get("amount")
    frequency = entities.get("frequency")

    steps = [
        "Define target amount and deadline.",
        "Keep emergency cash separate from investing capital.",
        "Choose an allocation that matches risk tolerance and time horizon.",
    ]
    if goal == "retirement":
        steps.append("Estimate retirement spending, then compare required portfolio value with current savings.")
    elif goal == "house":
        steps.append("Use lower-risk savings for money needed in the next few years.")
    elif goal == "education":
        steps.append("Match the portfolio risk to the date tuition will be needed.")
    elif goal == "emergency_fund":
        steps.append("Prioritize liquidity before return.")

    return {
        "agent": "financial_planning",
        "goal": goal,
        "target_amount": amount,
        "frequency": frequency,
        "user_age": profile.age if profile else None,
        "risk_profile": profile.risk_profile if profile else None,
        "plan_steps": steps,
        "message": f"Planning flow prepared for {goal}.",
        "disclaimer": "This is planning education, not regulated financial advice.",
    }


async def arun(*args, **kwargs) -> dict:
    return run(*args, **kwargs)
