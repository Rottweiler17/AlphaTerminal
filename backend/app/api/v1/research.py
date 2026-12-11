from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException

from backend.app.core.config import settings

router = APIRouter(tags=["research"])


@router.get("/models")
def list_models() -> list[dict]:
    """Meta-label models with walk-forward metrics and promotion-gate status."""
    out = []
    for d in sorted(settings.models_root.glob("meta_*_lgbm")):
        meta_path = d / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text("utf-8"))
        wf = meta.get("walk_forward", {})
        out.append(
            {
                "name": d.name,
                "symbol": meta.get("symbol"),
                "timeframe": meta.get("timeframe"),
                "validated": meta.get("validated", False),
                "validation_rule": meta.get("validation_rule"),
                "candidates": wf.get("candidates"),
                "features": wf.get("features"),
                "logreg": wf.get("logreg", {}).get("metrics"),
                "lgbm": wf.get("lgbm", {}).get("metrics"),
                "folds": wf.get("lgbm", {}).get("folds"),
                "shap_top": wf.get("shap_top"),
            }
        )
    return out


@router.get("/backtests/latest")
def latest_backtest() -> dict:
    root = settings.data_root / "backtests"
    runs = (
        sorted(p for p in root.glob("*") if (p / "summary.json").exists()) if root.exists() else []
    )
    if not runs:
        raise HTTPException(status_code=404, detail="No backtest runs yet")
    summary = json.loads((runs[-1] / "summary.json").read_text("utf-8"))
    return {"run": runs[-1].name, **summary}
