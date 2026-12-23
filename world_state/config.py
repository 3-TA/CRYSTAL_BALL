"""Initial research universe and a deliberately small, auditable metric registry."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import os

# SEC supplies entity mapping, so no fragile hard-coded CIKs are required.
COMPANY_TICKERS = ("NVDA", "MSFT", "GOOGL", "AMZN", "META", "ORCL", "AMD", "AVGO", "MU")
PRICE_TICKERS = (*COMPANY_TICKERS, "SPY", "SOXX", "QQQ")

# Concept names are in order of preference. Alternative tags must not be summed.
# unit is the expected SEC unit; cash flows reported year-to-date are NOT converted to quarters.
SEC_METRICS = {
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"),
    "gross_profit": ("GrossProfit",),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "research_development": ("ResearchAndDevelopmentExpense",),
    "operating_cashflow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    "cash": ("CashAndCashEquivalentsAtCarryingValue",),
    "inventories": ("InventoryNet",),
    "diluted_eps": ("EarningsPerShareDiluted",),
}
SEC_METRIC_UNITS = {m: "USD/shares" if m == "diluted_eps" else "USD" for m in SEC_METRICS}

FRED_SERIES = {
    "DGS10": "10-year US Treasury yield (%)", "DGS2": "2-year US Treasury yield (%)",
    "FEDFUNDS": "Effective fed funds rate (%)", "SOFR": "Secured overnight financing rate (%)",
    "VIXCLS": "VIX volatility index", "BAMLH0A0HYM2": "US high-yield credit spread (%)",
    "CPIAUCSL": "Consumer price index", "UNRATE": "Unemployment rate (%)",
    "INDPRO": "Industrial production index", "GDPC1": "Real GDP (billions, SAAR)",
    "DTWEXBGS": "Broad trade-weighted US dollar index",
}

@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(__file__).resolve().parents[1] / "data" / "world_state"
    sec_user_agent: str = os.getenv("SEC_USER_AGENT", "").strip()
    fred_key: str = os.getenv("FRED_API_KEY", "").strip()
    request_timeout: int = 35
    cache_sec_hours: float = 18
    cache_macro_hours: float = 12
    cache_prices_hours: float = 10
    cache_news_hours: float = 3
