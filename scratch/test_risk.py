import sys
import os
import json

# Add src to path
sys.path.append(os.getcwd())

from src.nodes.risk_assessment import run
from src.models import UserProfile, Position

# Mock user with a concentrated portfolio
mock_user = UserProfile(
    user_id="test_user",
    full_name="Risk Tester",
    risk_profile="moderate",
    base_currency="USD",
    positions=[
        Position(ticker="AAPL", quantity=100, avg_cost=150.0, currency="USD"),
        Position(ticker="NVDA", quantity=50, avg_cost=400.0, currency="USD"),
        Position(ticker="AMZN", quantity=10, avg_cost=3000.0, currency="USD"),
    ]
)

# Test Query: Stress test
query = "what is my downside risk if markets drop 30%?"
entities = {"topics": ["downside risk"]}

print(f"Query: {query}\n")
result = run(user=mock_user, query=query, entities=entities)

print(json.dumps(result, indent=2))
