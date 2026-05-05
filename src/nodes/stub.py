from src.models import ClassifierOutput


def not_implemented_response(classified: ClassifierOutput | dict, agent: str | None = None) -> dict:
    if isinstance(classified, ClassifierOutput):
        selected_agent = agent or classified.agent
        intent = classified.intent
        entities = classified.entities
    else:
        selected_agent = agent or str(classified.get("agent", "general_query"))
        intent = str(classified.get("intent", selected_agent))
        entities = dict(classified.get("entities", {}))

    return {
        "agent": selected_agent,
        "intent": intent,
        "entities": entities,
        "implemented": False,
        "message": f"{selected_agent} is not implemented in this build. Routing and entity extraction are available for manual testing.",
    }
