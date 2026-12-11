"""Meta-label models with purged walk-forward evaluation and isotonic calibration.

Decision rule (no threshold tuning): take a candidate when its calibrated win probability
gives positive expected R using win/loss magnitudes estimated on the *training* window:
    EV = p * avg_win_r + (1 - p) * avg_loss_r  >  min_edge_r
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.app.ml.validation import purged_walk_forward, time_split_purged

LGB_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 80,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "verbose": -1,
    "seed": 7,
    "deterministic": True,
}
LGB_ROUNDS = 300


@dataclass
class FittedMeta:
    kind: str
    model: object
    calibrator: IsotonicRegression
    avg_win_r: float
    avg_loss_r: float
    features: list[str]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        raw = _raw_predict(self.kind, self.model, x)
        return self.calibrator.predict(raw)

    def expected_r(self, x: np.ndarray) -> np.ndarray:
        p = self.predict_proba(x)
        return p * self.avg_win_r + (1 - p) * self.avg_loss_r


def _raw_predict(kind: str, model: object, x: np.ndarray) -> np.ndarray:
    if kind == "lgbm":
        return model.predict(x)  # type: ignore[attr-defined]
    return model.predict_proba(np.nan_to_num(x))[:, 1]  # type: ignore[attr-defined]


def _fit_raw(kind: str, x: np.ndarray, y: np.ndarray) -> object:
    if kind == "lgbm":
        return lgb.train(LGB_PARAMS, lgb.Dataset(x, label=y), num_boost_round=LGB_ROUNDS)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(np.nan_to_num(x), y)
    return model


def fit_meta(
    kind: str,
    x: np.ndarray,
    y: np.ndarray,
    r: np.ndarray,
    entry: np.ndarray,
    exit_: np.ndarray,
    idx: np.ndarray,
    features: list[str],
) -> FittedMeta:
    fit_idx, cal_idx = time_split_purged(entry, exit_, idx)
    model = _fit_raw(kind, x[fit_idx], y[fit_idx])
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(_raw_predict(kind, model, x[cal_idx]), y[cal_idx])
    r_train = r[idx]
    wins, losses = r_train[r_train > 0], r_train[r_train <= 0]
    return FittedMeta(
        kind=kind,
        model=model,
        calibrator=calibrator,
        avg_win_r=float(wins.mean()) if len(wins) else 0.0,
        avg_loss_r=float(losses.mean()) if len(losses) else -1.0,
        features=features,
    )


@dataclass
class WalkForwardResult:
    kind: str
    oos: pl.DataFrame  # one row per OOS candidate with p, ev, taken, r_net
    folds: list[dict] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def _calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p >= lo) & (p <= hi)
        if m.sum():
            rows.append(
                {
                    "p_mean": round(float(p[m].mean()), 3),
                    "win_rate": round(float(y[m].mean()), 3),
                    "n": int(m.sum()),
                }
            )
    return rows


def walk_forward(
    ds: pl.DataFrame,
    features: list[str],
    kind: str = "lgbm",
    min_edge_r: float = 0.05,
    test_months: int = 6,
    min_train_months: int = 24,
) -> WalkForwardResult:
    x = ds.select([pl.col(c).cast(pl.Float64) for c in features]).to_numpy()
    y = ds["y"].to_numpy()
    r = ds["r_net"].to_numpy()
    entry = ds["entry_utc"].dt.replace_time_zone(None).to_numpy()
    exit_ = ds["exit_utc"].dt.replace_time_zone(None).to_numpy()

    folds = purged_walk_forward(entry, exit_, test_months, min_train_months)
    parts, fold_rows = [], []
    for f in folds:
        meta = fit_meta(kind, x, y, r, entry, exit_, f.train_idx, features)
        p = meta.predict_proba(x[f.test_idx])
        ev = p * meta.avg_win_r + (1 - p) * meta.avg_loss_r
        taken = ev > min_edge_r
        parts.append(
            ds[f.test_idx]
            .select("signal_utc", "entry_utc", "exit_utc", "setup", "side", "r_net", "y")
            .with_columns(pl.Series("p", p), pl.Series("ev", ev), pl.Series("taken", taken))
        )
        r_test = r[f.test_idx]
        fold_rows.append(
            {
                "test_start": f.test_start.date().isoformat(),
                "n_train": int(len(f.train_idx)),
                "n_test": int(len(f.test_idx)),
                "auc": round(float(roc_auc_score(y[f.test_idx], p)), 3)
                if len(set(y[f.test_idx])) > 1
                else None,
                "base_e": round(float(r_test.mean()), 3),
                "taken": int(taken.sum()),
                "taken_e": round(float(r_test[taken].mean()), 3) if taken.any() else None,
            }
        )

    oos = pl.concat(parts) if parts else pl.DataFrame()
    metrics: dict = {}
    if oos.height:
        p, yy, rr = oos["p"].to_numpy(), oos["y"].to_numpy(), oos["r_net"].to_numpy()
        tk = oos["taken"].to_numpy()
        metrics = {
            "oos_candidates": int(oos.height),
            "auc": round(float(roc_auc_score(yy, p)), 4) if len(set(yy)) > 1 else None,
            "brier": round(float(brier_score_loss(yy, p)), 4),
            "brier_base_rate": round(float(brier_score_loss(yy, np.full_like(p, yy.mean()))), 4),
            "base_win_rate": round(float(yy.mean()), 4),
            "base_expectancy_r": round(float(rr.mean()), 4),
            "taken": int(tk.sum()),
            "taken_share": round(float(tk.mean()), 4),
            "taken_win_rate": round(float(yy[tk].mean()), 4) if tk.any() else None,
            "taken_expectancy_r": round(float(rr[tk].mean()), 4) if tk.any() else None,
            "rejected_expectancy_r": round(float(rr[~tk].mean()), 4) if (~tk).any() else None,
            "calibration": _calibration_table(p, yy),
        }
    return WalkForwardResult(kind=kind, oos=oos, folds=fold_rows, metrics=metrics)


def shap_importance(meta: FittedMeta, x: np.ndarray, top: int = 15) -> list[tuple[str, float]]:
    """Mean |SHAP| per feature (LightGBM native TreeSHAP contributions)."""
    if meta.kind != "lgbm":
        return []
    contrib = meta.model.predict(x, pred_contrib=True)[:, :-1]  # type: ignore[attr-defined]
    imp = np.abs(contrib).mean(axis=0)
    order = np.argsort(imp)[::-1][:top]
    return [(meta.features[i], round(float(imp[i]), 4)) for i in order]
