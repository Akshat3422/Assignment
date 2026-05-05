def run(user=None, entities: dict | None = None, query: str = "", classified=None, **__) -> dict:
    entities = entities or getattr(classified, "entities", {}) or {}
    topics = entities.get("topics", [])
    topic = topics[0] if topics else "account"
    steps = {
        "login": ["Check email spelling.", "Reset password.", "Confirm any 2FA prompt.", "Contact support if locked."],
        "password": ["Open account settings.", "Choose reset password.", "Use a strong unique password.", "Sign in again."],
        "bank account": ["Open linked accounts.", "Remove or add bank.", "Complete verification.", "Wait for confirmation."],
        "withdraw": ["Open transfers.", "Choose withdraw.", "Select bank and amount.", "Review settlement timing."],
    }.get(topic, ["Open the relevant app screen.", "Check status and notifications.", "Contact support if the issue persists."])
    return {
        "agent": "customer_support",
        "topic": topic,
        "entities": entities,
        "steps": steps,
        "escalate": "can't" in query.lower() or "didn't go through" in query.lower(),
    }


async def arun(*args, **kwargs) -> dict:
    return run(*args, **kwargs)
