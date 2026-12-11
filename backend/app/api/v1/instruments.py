from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.app.domain.instruments import InstrumentSpec, get_instrument, list_instruments

router = APIRouter(prefix="/instruments", tags=["instruments"])


@router.get("", response_model=list[InstrumentSpec])
def get_all_instruments() -> list[InstrumentSpec]:
    return list_instruments()


@router.get("/{symbol}", response_model=InstrumentSpec)
def get_single_instrument(symbol: str) -> InstrumentSpec:
    spec = get_instrument(symbol)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"Instrument '{symbol}' not found")
    return spec
