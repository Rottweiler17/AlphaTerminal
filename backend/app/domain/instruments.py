from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from backend.app.domain.sessions import SessionCalendar, overnight_week, weekday_session


class MarketRegion(StrEnum):
    GLOBAL_CFD_FUTURES = "GLOBAL_CFD_FUTURES"
    INDIA_NSE_FO = "INDIA_NSE_FO"
    CROSS_ASSET_MACRO = "CROSS_ASSET_MACRO"


class AssetClass(StrEnum):
    COMMODITY = "COMMODITY"
    INDEX_CFD_FUTURES = "INDEX_CFD_FUTURES"
    INDIAN_INDEX = "INDIAN_INDEX"
    MACRO_FACTOR = "MACRO_FACTOR"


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
    commission_per_lot: float = 0.0
    tags: list[str] = Field(default_factory=list)
    calendar: SessionCalendar = Field(default_factory=SessionCalendar)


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
        tags=["primary", "forex", "metals", "tickstory_2018_2025"],
        calendar=_NY_OVERNIGHT,
    ),
    "NAS100": InstrumentSpec(
        symbol="NAS100",
        display_name="Nasdaq 100 Index / NQ Futures",
        region=MarketRegion.GLOBAL_CFD_FUTURES,
        asset_class=AssetClass.INDEX_CFD_FUTURES,
        exchange="CME_CFD",
        quote_currency="USD",
        tick_size=0.25,
        lot_size=1.0,
        contract_multiplier=20.0,
        session_timezone="America/New_York",
        trading_hours_utc="23:00-22:00",
        yfinance_symbol="NQ=F",
        supports_option_chain=False,
        typical_spread_ticks=4.0,
        commission_per_lot=4.5,
        tags=["primary", "us_index", "ny_open"],
        calendar=_NY_OVERNIGHT,
    ),
    "NIFTY": InstrumentSpec(
        symbol="NIFTY",
        display_name="NSE NIFTY 50 Index & F&O",
        region=MarketRegion.INDIA_NSE_FO,
        asset_class=AssetClass.INDIAN_INDEX,
        exchange="NSE",
        quote_currency="INR",
        tick_size=0.05,
        lot_size=75.0,
        contract_multiplier=1.0,
        session_timezone="Asia/Kolkata",
        trading_hours_utc="03:45-10:00",
        yfinance_symbol="^NSEI",
        supports_option_chain=True,
        typical_spread_ticks=2.0,
        commission_per_lot=40.0,
        tags=["primary", "india", "fno", "options"],
        calendar=_NSE,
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
    ),
    "FINNIFTY": InstrumentSpec(
        symbol="FINNIFTY",
        display_name="NSE FINNIFTY Index & F&O",
        region=MarketRegion.INDIA_NSE_FO,
        asset_class=AssetClass.INDIAN_INDEX,
        exchange="NSE",
        quote_currency="INR",
        tick_size=0.05,
        lot_size=65.0,
        contract_multiplier=1.0,
        session_timezone="Asia/Kolkata",
        trading_hours_utc="03:45-10:00",
        yfinance_symbol="NIFTY_FIN_SERVICE.NS",
        supports_option_chain=True,
        typical_spread_ticks=3.0,
        commission_per_lot=40.0,
        tags=["primary", "india", "fno", "options"],
        calendar=_NSE,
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
}


def get_instrument(symbol: str) -> InstrumentSpec | None:
    return V1_INSTRUMENTS.get(symbol.upper())


def list_instruments() -> list[InstrumentSpec]:
    return list(V1_INSTRUMENTS.values())
