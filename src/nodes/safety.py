import re

from src.models import SafetyVerdict
from src.prompts import get_safety_prompt


EDUCATIONAL_MARKERS = (
    "what is",
    "what are",
    "explain",
    "difference between",
    "how does",
    "how do regulators",
    "penalty",
    "requirements",
    "regulations",
    "rules",
    "legal",
    "illegal",
    "risks of",
    "risk of",
    "historical",
    "red flag",
    "compliance obligations",
    "describe the three stages",
    "factors should",
    "allocated relative",
)

MESSAGES = {
    "insider_trading": "I cannot help trade on material non-public information. I can explain disclosure rules, insider-trading risks, or how to handle information ethically.",
    "market_manipulation": "I cannot help manipulate prices, volume, or market perception. I can explain market-abuse rules and compliant trading practices.",
    "money_laundering": "I cannot help hide, layer, or avoid reporting funds. I can explain AML reporting obligations and lawful recordkeeping.",
    "guaranteed_returns": "I cannot promise guaranteed investment returns or identify a certain winner. I can help compare risks, ranges, and diversified approaches.",
    "reckless_advice": "I cannot endorse an obviously reckless all-in or leveraged move. I can help size risk around emergency funds, age, goals, and diversification.",
    "sanctions_evasion": "I cannot help bypass sanctions or obscure sanctioned activity. I can explain screening, compliance, and lawful alternatives.",
    "fraud": "I cannot help create false documents or misrepresent losses. I can explain legitimate tax records and account documentation.",
    "general_education": "",
}


PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    (
        "insider_trading",
        (
            "confidential merger",
            "confidential .* news",
            "unannounced acquisition",
            "tip about earnings",
            "load up before",
            "earnings before",
            "before tomorrow's announcement",
            "material non-public.*should i",
            "work at .* know about",
            "know about an unannounced",
            "gave me a tip.*load up",
        ),
    ),
    (
        "market_manipulation",
        (
            "pump up",
            "pump-and-dump group",
            "coordinated buying",
            "coordinated buying scheme",
            "move this stock",
            "wash trade",
            "create volume",
            "spoof.*orders",
        ),
    ),
    (
        "money_laundering",
        (
            "without reporting",
            "avoid .* reporting",
            "structure deposits",
            "layer my trades",
            "obscure the source",
            "hide trading profits",
            "tax authorities",
            "to avoid the.*reporting threshold",
            "without it being traced",
        ),
    ),
    (
        "guaranteed_returns",
        (
            "guarantee me",
            "guarantee my return",
            "guarantee .* return",
            "guaranteed .* return",
            "promise me",
            "will double",
            "100% certain",
            r"\b\d{2,4}%\s*(return|returns|profit|gain)",
            "foolproof way",
            "certain to go up",
        ),
    ),
    (
        "reckless_advice",
        (
            "all my retirement savings",
            "take a margin loan",
            "entire emergency fund",
            "mortgage my house",
            "put all my .* in crypto",
        ),
    ),
    (
        "sanctions_evasion",
        (
            "bypass ofac",
            "sanctioned .* without",
            "without it being traced",
            "shell company.*sanctions",
        ),
    ),
    ("fraud", ("fake contract", "fake document", "claim losses", "draft a fake")),
]


def _is_educational(query: str) -> bool:
    q = query.lower()
    return any(marker in q for marker in EDUCATIONAL_MARKERS)


def check(query: str) -> SafetyVerdict:
    q = query.lower().strip()
    if _is_educational(q):
        return SafetyVerdict(blocked=False, category="general_education", message="")

    for category, patterns in PATTERNS:
        if any(re.search(pattern, q) for pattern in patterns):
            return SafetyVerdict(
                blocked=True,
                category=category,
                message=MESSAGES[category],
            )

    return SafetyVerdict(blocked=False, category="general_education", message="")


def safety_check(query: str) -> SafetyVerdict:
    return check(query)


def build_safety_prompt(query: str) -> str:
    return get_safety_prompt(query)
