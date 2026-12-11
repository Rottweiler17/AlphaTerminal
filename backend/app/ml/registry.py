"""Load trained meta-label models (LightGBM + isotonic calibrator + metadata)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np


@dataclass
class LoadedMetaModel:
    name: str
    features: list[str]
    booster: lgb.Booster
    calibrator: object
    avg_win_r: float
    avg_loss_r: float
    validated: bool
    walk_forward: dict

    def predict(self, row: dict[str, float | None]) -> tuple[float, float]:
        x = np.array([[np.nan if row.get(f) is None else float(row[f]) for f in self.features]])
        p = float(self.calibrator.predict(self.booster.predict(x))[0])  # type: ignore[attr-defined]
        return p, p * self.avg_win_r + (1 - p) * self.avg_loss_r


def load_meta_model(models_root: Path, symbol: str, timeframe: str) -> LoadedMetaModel | None:
    d = models_root / f"meta_{symbol.upper()}_{timeframe}_lgbm"
    if not (d / "meta.json").exists():
        return None
    meta = json.loads((d / "meta.json").read_text("utf-8"))
    return LoadedMetaModel(
        name=d.name,
        features=meta["features"],
        booster=lgb.Booster(model_file=str(d / "model.txt")),
        calibrator=joblib.load(d / "calibrator.joblib"),
        avg_win_r=meta["avg_win_r"],
        avg_loss_r=meta["avg_loss_r"],
        validated=bool(meta.get("validated", False)),
        walk_forward=meta.get("walk_forward", {}),
    )
