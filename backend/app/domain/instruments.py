from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field

from backend.app.domain.sessions import (
    SessionCalendar,
    SessionEra,
    all_week,
    overnight_week,
    weekday_session,
)


class MarketRegion(StrEnum):
    GLOBAL_CFD_FUTURES = "GLOBAL_CFD_FUTURES"
    INDIA_NSE_FO = "INDIA_NSE_FO"
    CROSS_ASSET_MACRO = "CROSS_ASSET_MACRO"


class AssetClass(StrEnum):
    COMMODITY = "COMMODITY"
    INDEX_CFD_FUTURES = "INDEX_CFD_FUTURES"
    INDIAN_INDEX = "INDIAN_INDEX"
    MACRO_FACTOR = "MACRO_FACTOR"
    FOREX = "FOREX"
    CRYPTO = "CRYPTO"


class LotSizeEntry(BaseModel):
    effective_from: date
    lot_size: float
    reference: str = ""


class InstrumentSpec(BaseModel):
    """Canonical instrument specification across global and Indian F&O markets."""

    symbol: str
    display_name: str
    region: MarketRegion
    asset_class: AssetClass
    exchange: str
    quote_currency: str
    tick_size: float
    lot_size: float
    contract_multiplier: float = 1.0
    session_timezone: str
    trading_hours_utc: str
    yfinance_symbol: str | None = None
    supports_option_chain: bool = False
    typical_spread_ticks: float = 1.0
    commission_per_lot: float = 0.0  # per lot, round turn, quote currency
    tags: list[str] = Field(default_factory=list)
    calendar: SessionCalendar = Field(default_factory=SessionCalendar)
    mt5_symbol: str | None = None
    lot_size_history: list[LotSizeEntry] = Field(default_factory=list)

    def lot_size_on(self, on: date) -> float:
        """Exchange lot size in force on ``on`` (fail-closed outside verified history)."""
        if not self.lot_size_history:
            return self.lot_size
        applicable = [e for e in self.lot_size_history if e.effective_from <= on]
        if not applicable:
            first = min(e.effective_from for e in self.lot_size_history)
            raise ValueError(f"{self.symbol} lot size not verified before {first.isoformat()}")
        return max(applicable, key=lambda e: e.effective_from).lot_size


# 18:00-17:00 New York, Sunday open to Friday close; trading day and H4 grid end at 17:00 NY.
_NY_OVERNIGHT = SessionCalendar(
    timezone="America/New_York",
    trading_day_end_local="17:00",
    bar_anchor_local="17:00",
    windows=overnight_week("18:00", "17:00"),
)
# NSE cash/F&O session 09:15-15:30 IST; bars anchored at the 09:15 open.
_NSE = SessionCalendar(
    timezone="Asia/Kolkata",
    trading_day_end_local="16:00",
    bar_anchor_local="09:15",
    windows=weekday_session("09:15", "15:30"),
)
# Cboe VIX index dissemination incl. global trading hours, Monday-Friday.
_VIX = SessionCalendar(
    timezone="America/New_York",
    trading_day_end_local="17:00",
    bar_anchor_local="00:00",
    windows=weekday_session("03:15", "16:15"),
)

# USTEC CFD (broker MT5 feed): schedule changed twice, verified from the M1 export.
_USTEC = SessionCalendar(
    timezone="America/New_York",
    trading_day_end_local="17:00",
    bar_anchor_local="17:00",
    windows=overnight_week("18:00", "17:00"),
    history=[
        SessionEra(
            until=date(2023, 6, 9),
            windows=overnight_week("18:30", "16:00"),
            note="16:00 close, 18:30 reopen",
        ),
        SessionEra(
            until=date(2023, 10, 30),
            windows=overnight_week("18:05", "17:00"),
            note="17:00 close, 18:05 reopen",
        ),
    ],
)
# Spot FX: Sunday 17:00 NY open to Friday 17:00 NY close, no daily break.
_FX = SessionCalendar(
    timezone="America/New_York",
    trading_day_end_local="17:00",
    bar_anchor_local="17:00",
    windows=overnight_week("17:00", "17:00"),
)
_CRYPTO = SessionCalendar(timezone="UTC", windows=all_week())
# ^TNX (CBOE 10Y yield index) prints 08:20-15:05 New York on weekdays.
_UST = SessionCalendar(
    timezone="America/New_York",
    trading_day_end_local="17:00",
    bar_anchor_local="08:20",
    windows=weekday_session("08:20", "15:05"),
)

# NSE index-derivative lot sizes. The Nov-2024 SEBI contract-value revision set 75/30/65;
# NSE circular (Oct 2025) revised to 65/30/60 for contracts from 2025-12-30. BANKNIFTY's
# interim 35 lot's start date is unverified, so its history starts at the latest revision.
_NSE_LOT_REF_2025 = "NSE circular Oct-2025: index derivative lot revision eff. 2025-12-30"
_NSE_LOT_REF_2024 = "SEBI min contract value revision eff. 2024-11-20"

V1_INSTRUMENTS: dict[str, InstrumentSpec] = {
    "XAUUSD": InstrumentSpec(
        symbol="XAUUSD",
        display_name="Gold Spot / USD",
        region=MarketRegion.GLOBAL_CFD_FUTURES,
        asset_class=AssetClass.COMMODITY,
        exchange="OTC_FX_CFD",
        quote_currency="USD",
        tick_size=0.01,
        lot_size=1.0,
        contract_multiplier=100.0,
        session_timezone="America/New_York",
        trading_hours_utc="23:00-22:00",
        yfinance_symbol="GC=F",
        supports_option_chain=False,
        typical_spread_ticks=18.0,
        commission_per_lot=7.0,
        tags=["primary", "metals", "mt5_2021_present", "tickstory_backfill_2018_2021"],
        calendar=_NY_OVERNIGHT,
        mt5_symbol="XAUUSD",
    ),
    "NAS100": InstrumentSpec(
        symbol="NAS100",
        display_name="Nasdaq 100 (USTEC CFD)",
        region=MarketRegion.GLOBAL_CFD_FUTURES,
        asset_class=AssetClass.INDEX_CFD_FUTURES,
        exchange="OTC_INDEX_CFD",
        quote_currency="USD",
        tick_size=0.25,
        lot_size=1.0,
        contract_multiplier=1.0,
        session_timezone="America/New_York",
        trading_hours_utc="23:00-22:00",
        yfinance_symbol=None,
        supports_option_chain=False,
        typical_spread_ticks=4.0,
        commission_per_lot=0.0,
        tags=["primary", "us_index", "ny_open", "mt5_2021_present"],
        calendar=_USTEC,
        mt5_symbol="USTEC",
    ),
    "NIFTY": InstrumentSpec(
        symbol="NIFTY",
        display_name="NSE NIFTY 50 Index & F&O",
        region=MarketRegion.INDIA_NSE_FO,
        asset_class=AssetClass.INDIAN_INDEX,
        exchange="NSE",
        quote_currency="INR",
        tick_size=0.05,
        lot_size=65.0,
        contract_multiplier=1.0,
        session_timezone="Asia/Kolkata",
        trading_hours_utc="03:45-10:00",
        yfinance_symbol="^NSEI",
        supports_option_chain=True,
        typical_spread_ticks=2.0,
        commission_per_lot=40.0,
        tags=["primary", "india", "fno", "options"],
        calendar=_NSE,
        lot_size_history=[
            LotSizeEntry(
                effective_from=date(2024, 11, 20), lot_size=75, reference=_NSE_LOT_REF_2024
            ),
            LotSizeEntry(
                effective_from=date(2025, 12, 30), lot_size=65, reference=_NSE_LOT_REF_2025
            ),
        ],
    ),
    "BANKNIFTY": InstrumentSpec(
        symbol="BANKNIFTY",
        display_name="NSE BANKNIFTY Index & F&O",
        region=MarketRegion.INDIA_NSE_FO,
        asset_class=AssetClass.INDIAN_INDEX,
        exchange="NSE",
        quote_currency="INR",
        tick_size=0.05,
        lot_size=30.0,
        contract_multiplier=1.0,
        session_timezone="Asia/Kolkata",
        trading_hours_utc="03:45-10:00",
        yfinance_symbol="^NSEBANK",
        supports_option_chain=True,
        typical_spread_ticks=3.0,
        commission_per_lot=40.0,
        tags=["primary", "india", "fno", "options"],
        calendar=_NSE,
        lot_size_history=[
            LotSizeEntry(
                effective_from=date(2025, 12, 30), lot_size=30, reference=_NSE_LOT_REF_2025
            ),
        ],
    ),
    "FINNIFTY": InstrumentSpec(
        symbol="FINNIFTY",
        display_name="NSE FINNIFTY Index & F&O",
        region=MarketRegion.INDIA_NSE_FO,
        asset_class=AssetClass.INDIAN_INDEX,
        exchange="NSE",
        quote_currency="INR",
        tick_size=0.05,
        lot_size=60.0,
        contract_multiplier=1.0,
        session_timezone="Asia/Kolkata",
        trading_hours_utc="03:45-10:00",
        yfinance_symbol="NIFTY_FIN_SERVICE.NS",
        supports_option_chain=True,
        typical_spread_ticks=3.0,
        commission_per_lot=40.0,
        tags=["primary", "india", "fno", "options"],
        calendar=_NSE,
        lot_size_history=[
            LotSizeEntry(
                effective_from=date(2024, 11, 20), lot_size=65, reference=_NSE_LOT_REF_2024
            ),
            LotSizeEntry(
                effective_from=date(2025, 12, 30), lot_size=60, reference=_NSE_LOT_REF_2025
            ),
        ],
    ),
    "DXY": InstrumentSpec(
        symbol="DXY",
        display_name="US Dollar Index (Macro Factor)",
        region=MarketRegion.CROSS_ASSET_MACRO,
        asset_class=AssetClass.MACRO_FACTOR,
        exchange="ICE",
        quote_currency="USD",
        tick_size=0.005,
        lot_size=1.0,
        contract_multiplier=1.0,
        session_timezone="America/New_York",
        trading_hours_utc="00:00-23:59",
        yfinance_symbol="DX-Y.NYB",
        tags=["macro", "context", "xau_driver"],
        calendar=_NY_OVERNIGHT,
    ),
    "VIX": InstrumentSpec(
        symbol="VIX",
        display_name="CBOE Volatility Index (Regime Factor)",
        region=MarketRegion.CROSS_ASSET_MACRO,
        asset_class=AssetClass.MACRO_FACTOR,
        exchange="CBOE",
        quote_currency="USD",
        tick_size=0.01,
        lot_size=1.0,
        contract_multiplier=1.0,
        session_timezone="America/New_York",
        trading_hours_utc="00:00-23:59",
        yfinance_symbol="^VIX",
        tags=["macro", "volatility", "nq_driver"],
        calendar=_VIX,
    ),
    "EURUSD": InstrumentSpec(
        symbol="EURUSD",
        display_name="Euro / US Dollar",
        region=MarketRegion.GLOBAL_CFD_FUTURES,
        asset_class=AssetClass.FOREX,
        exchange="OTC_FX",
        quote_currency="USD",
        tick_size=0.00001,
        lot_size=1.0,
        contract_multiplier=100000.0,
        session_timezone="America/New_York",
        trading_hours_utc="22:00-22:00",
        typical_spread_ticks=6.0,
        commission_per_lot=7.0,
        tags=["fx", "context", "dxy_component", "smt_pair"],
        calendar=_FX,
        mt5_symbol="EURUSD",
    ),
    "GBPUSD": InstrumentSpec(
        symbol="GBPUSD",
        display_name="British Pound / US Dollar",
        region=MarketRegion.GLOBAL_CFD_FUTURES,
        asset_class=AssetClass.FOREX,
        exchange="OTC_FX",
        quote_currency="USD",
        tick_size=0.00001,
        lot_size=1.0,
        contract_multiplier=100000.0,
        session_timezone="America/New_York",
        trading_hours_utc="22:00-22:00",
        typical_spread_ticks=9.0,
        commission_per_lot=7.0,
        tags=["fx", "context", "smt_pair"],
        calendar=_FX,
        mt5_symbol="GBPUSD",
    ),
    "BTCUSD": InstrumentSpec(
        symbol="BTCUSD",
        display_name="Bitcoin / US Dollar (CFD)",
        region=MarketRegion.GLOBAL_CFD_FUTURES,
        asset_class=AssetClass.CRYPTO,
        exchange="OTC_CRYPTO_CFD",
        quote_currency="USD",
        tick_size=0.01,
        lot_size=1.0,
        contract_multiplier=1.0,
        session_timezone="UTC",
        trading_hours_utc="00:00-24:00",
        typical_spread_ticks=2000.0,
        tags=["crypto", "context", "risk_sentiment"],
        calendar=_CRYPTO,
        mt5_symbol="BTCUSD",
    ),
    "US10Y": InstrumentSpec(
        symbol="US10Y",
        display_name="US 10Y Treasury Yield (Macro Factor, x10)",
        region=MarketRegion.CROSS_ASSET_MACRO,
        asset_class=AssetClass.MACRO_FACTOR,
        exchange="CBOE",
        quote_currency="USD",
        tick_size=0.001,
        lot_size=1.0,
        contract_multiplier=1.0,
        session_timezone="America/New_York",
        trading_hours_utc="13:20-20:05",
        yfinance_symbol="^TNX",
        tags=["macro", "rates", "xau_driver", "nq_driver"],
        calendar=_UST,
    ),
}


def get_instrument(symbol: str) -> InstrumentSpec | None:
    return V1_INSTRUMENTS.get(symbol.upper())


def list_instruments() -> list[InstrumentSpec]:
    return list(V1_INSTRUMENTS.values())
