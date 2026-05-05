import math
import re
from typing import Optional
import yfinance as yf


def _compound_lump_sum(amount: float, rate: float, years: int) -> float:
    return amount * ((1 + rate) ** years)


def _recurring_future_value(amount: float, rate: float, years: int, frequency: str) -> float:
    periods = {"daily": 365, "weekly": 52, "monthly": 12, "yearly": 1}.get(frequency, 12)
    periodic_rate = rate / periods if rate else 0
    n_periods = years * periods
    if periodic_rate == 0:
        return amount * n_periods
    return amount * ((((1 + periodic_rate) ** n_periods) - 1) / periodic_rate)


def _mortgage_payment(principal: float, annual_rate: float, years: int) -> float:
    monthly_rate = annual_rate / 12
    n_months = years * 12
    if monthly_rate == 0:
        return principal / n_months
    return principal * (monthly_rate * (1 + monthly_rate) ** n_months) / (((1 + monthly_rate) ** n_months) - 1)


def _get_fx_rate(from_cur: str, to_cur: str) -> Optional[float]:
    """Fetch live FX rate using yfinance."""
    if from_cur.upper() == to_cur.upper():
        return 1.0
    symbol = f"{from_cur.upper()}{to_cur.upper()}=X"
    try:
        data = yf.Ticker(symbol).fast_info
        return data.last_price
    except Exception:
        return None


def _estimate_us_ltcg(profit: float) -> dict:
    """Simplified US LTCG tax estimate (2024 single filer brackets)."""
    # 0% up to ~$47k, 15% up to ~$518k, 20% above
    if profit <= 47025:
        tax = 0.0
        rate = 0.0
    elif profit <= 518900:
        tax = (profit - 47025) * 0.15
        rate = 0.15
    else:
        tax = (518900 - 47025) * 0.15 + (profit - 518900) * 0.20
        rate = 0.20
    
    return {
        "estimated_tax": round(tax, 2),
        "effective_rate": round((tax / profit * 100), 2) if profit > 0 else 0.0,
        "bracket": f"{int(rate*100)}%",
        "note": "This is a simplified estimate for a single filer with no other income. Actual tax depends on total taxable income and filing status."
    }


def run(user=None, entities: dict | None = None, query: str = "", classified=None, **__) -> dict:
    entities = entities or getattr(classified, "entities", {}) or {}
    amount = float(entities.get("amount") or 0)
    rate = float(entities.get("rate") or 0)
    years = int(entities.get("period_years") or 0)
    frequency = entities.get("frequency")
    q = query.lower()

    if "mortgage" in q and amount and years:
        payment = _mortgage_payment(amount, rate, years)
        return {
            "agent": "financial_calculator",
            "calculation": "mortgage_payment",
            "result": round(payment, 2),
            "unit": "monthly_payment",
            "message": f"Your estimated monthly mortgage payment would be {round(payment, 2)} over {years} years at {rate*100}% interest.",
            "formula_used": "Standard amortizing loan formula",
            "inputs": entities,
        }

    if "convert" in q:
        # Try to find target currency
        currencies = re.findall(r"(USD|EUR|GBP|JPY|SGD|AUD|CAD|CHF|CNY|HKD|INR)", query.upper())
        from_cur = entities.get("currency", "USD").upper()
        to_cur = "USD"
        if len(currencies) >= 2:
            from_cur, to_cur = currencies[0], currencies[1]
        elif len(currencies) == 1:
            to_cur = currencies[0]
            if to_cur == from_cur: # If they match, maybe the other one is in the query text differently
                 pass 

        fx_rate = _get_fx_rate(from_cur, to_cur)
        if fx_rate and amount:
            converted = amount * fx_rate
            return {
                "agent": "financial_calculator",
                "calculation": "fx_conversion",
                "result": round(converted, 2),
                "rate": round(fx_rate, 4),
                "from_currency": from_cur,
                "to_currency": to_cur,
                "message": f"{amount} {from_cur} is approximately {round(converted, 2)} {to_cur} at a rate of {round(fx_rate, 4)}.",
                "inputs": entities,
            }
        return {
            "agent": "financial_calculator",
            "calculation": "fx_conversion",
            "result": None,
            "message": f"I couldn't fetch a live rate for {from_cur} to {to_cur}. Please check the currency codes.",
            "inputs": entities,
        }

    if amount and years and frequency:
        value = _recurring_future_value(amount, rate, years, frequency)
        return {
            "agent": "financial_calculator",
            "calculation": "recurring_future_value",
            "result": round(value, 2),
            "message": f"If you invest {amount} {frequency} for {years} years at {rate*100}%, you would have approximately {round(value, 2)}.",
            "formula_used": "Future Value of an Annuity",
            "inputs": entities,
        }

    if amount and years:
        value = _compound_lump_sum(amount, rate, years)
        return {
            "agent": "financial_calculator",
            "calculation": "future_value",
            "result": round(value, 2),
            "message": f"A lump sum of {amount} invested for {years} years at {rate*100}% would grow to approximately {round(value, 2)}.",
            "formula_used": "Compound Interest Formula",
            "inputs": entities,
        }

    if "tax" in q or "capital gains" in q:
        if amount:
            estimate = _estimate_us_ltcg(amount)
            return {
                "agent": "financial_calculator",
                "calculation": "tax_estimate",
                "result": estimate["estimated_tax"],
                "details": estimate,
                "message": f"Estimated US LTCG tax on a {amount} profit is approximately {estimate['estimated_tax']} ({estimate['effective_rate']}% effective rate).",
                "inputs": entities,
            }
        return {
            "agent": "financial_calculator",
            "calculation": "tax_estimate",
            "result": None,
            "message": "I need the profit amount to estimate your capital gains tax.",
            "inputs": entities,
        }

    return {
        "agent": "financial_calculator",
        "calculation": "needs_more_inputs",
        "result": None,
        "message": "I can help with future value, mortgage payments, FX conversion, and tax estimates. I need an amount, rate, and period to perform most calculations.",
        "inputs": entities,
    }


async def arun(*args, **kwargs) -> dict:
    return run(*args, **kwargs)
