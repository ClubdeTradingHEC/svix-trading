"""
SVIX Peak-Reversion Signal Engine.

Event-driven allocation on the S&P 500: the strategy enters when the SVIX leaves its recent distribution
and starts to revert, holds the position over the horizon of the risk premium, and sizes it with a
Merton mean-variance ratio based on the Martin (2017) premium bound.

Every feature at date t only uses information available at the close of t (causal). The resulting weight
is executed on the next trading day.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from src.core.schemas import TradeSignal, VolatilityMetrics

_HOLDING_MODES = ("decay", "fixed", "tranches")


@dataclass(frozen=True)
class PeakSignalConfig:
    """
    Parameters of the peak-reversion signal. Thresholds, half-life and gamma are calibrated in-sample,
    then frozen for the out-of-sample evaluation.

    Attributes:
        zscore_window: Rolling window L (trading days) of the causal SVIX z-score.
        zscore_entry: Entry threshold on z(t-1).
        ema_span: Span of the short SVIX EMA used to confirm the reversal (SVIX(t) < EMA(t)).
        momentum_lag: SPX momentum confirmation S(t) > S(t - momentum_lag).
        require_confirmation: Require SVIX(t) < EMA(t) and positive SPX momentum (filters false peaks).
        holding_mode: "decay" (impulse then exponential decay), "fixed" (H-day window) or
            "tranches" (overlapping daily tranches over H days).
        half_life: Half-life (trading days) of the "decay" holding profile.
        holding_days: Holding window H (trading days) of the "fixed" and "tranches" profiles.
        gamma: Risk aversion of the Merton ratio w = (1 / gamma) * SVIX^2 / sigma_EWMA^2.
        ewma_lambda: Decay of the RiskMetrics EWMA variance of SPX returns.
        rv_window: Window (trading days) of the realized variance used in the VRP filter.
        require_positive_vrp: Enter only if VRP = SVIX^2 - RV^2 > 0.
        tail_spread_max_z: Optional regime filter: skip entries when the z-score of VIX^2 - SVIX^2
            exceeds this value. None disables the filter.
        max_weight: Upper bound of the target weight (the TradeSignal contract allows at most 1).
        min_holding: Holding level below which the position is closed, to avoid endless tiny tails.
    """

    zscore_window: int = 63
    zscore_entry: float = 1.5
    ema_span: int = 5
    momentum_lag: int = 2
    require_confirmation: bool = True
    holding_mode: str = "decay"
    half_life: float = 12.0
    holding_days: int = 21
    gamma: float = 3.0
    ewma_lambda: float = 0.94
    rv_window: int = 21
    require_positive_vrp: bool = True
    tail_spread_max_z: Optional[float] = None
    max_weight: float = 1.0
    min_holding: float = 0.01

    def __post_init__(self) -> None:
        if self.holding_mode not in _HOLDING_MODES:
            raise ValueError(f"holding_mode must be one of {_HOLDING_MODES}, got '{self.holding_mode}'.")
        if self.zscore_window < 2 or self.ema_span < 1 or self.momentum_lag < 1 or self.rv_window < 2:
            raise ValueError("Windows must be positive (zscore_window and rv_window >= 2).")
        if self.half_life <= 0 or self.holding_days < 1:
            raise ValueError("half_life and holding_days must be positive.")
        if self.gamma <= 0:
            raise ValueError("gamma must be strictly positive.")
        if not 0 < self.ewma_lambda < 1:
            raise ValueError("ewma_lambda must lie in (0, 1).")
        if not 0 < self.max_weight <= 1:
            raise ValueError("max_weight must lie in (0, 1] to respect the TradeSignal bounds.")
        if not 0 <= self.min_holding < 1:
            raise ValueError("min_holding must lie in [0, 1).")


class SVIXPeakSignalGenerator:
    """
    Translates a history of VolatilityMetrics into TradeSignals with the peak-reversion strategy.

    Pipeline: compute_features -> holding_profile -> target_weights -> generate_signals.
    """

    ANN_FACTOR = 252

    def __init__(self, config: Optional[PeakSignalConfig] = None) -> None:
        self.config = config or PeakSignalConfig()

    @staticmethod
    def metrics_to_frame(metrics_history: List[VolatilityMetrics]) -> pd.DataFrame:
        """Chronological, date-indexed DataFrame of the market state, without duplicate dates."""
        if not metrics_history:
            raise ValueError("Empty metrics history.")
        df = pd.DataFrame(
            {
                "date": [pd.Timestamp(m.date) for m in metrics_history],
                "svix": [m.svix_annualized for m in metrics_history],
                "vix": [m.vix_annualized for m in metrics_history],
                "spot": [m.underlying_price for m in metrics_history],
                "rate": [m.risk_free_rate for m in metrics_history],
                "dividend": [m.dividend_yield for m in metrics_history],
            }
        )
        if df["date"].duplicated().any():
            raise ValueError("Duplicate dates in the metrics history.")
        return df.sort_values("date").set_index("date")

    def compute_features(self, metrics_history: List[VolatilityMetrics]) -> pd.DataFrame:
        """
        Computes every causal feature of the strategy and the entry trigger.

        Columns added to the market state:
            log_ret: SPX daily log return.
            svix_mean: Rolling mean of the SVIX over zscore_window days.
            svix_z: Rolling z-score of the SVIX over zscore_window days (current day included).
            svix_ema: Short EMA of the SVIX.
            ewma_var: Annualized RiskMetrics EWMA variance of SPX returns.
            rv_var: Annualized realized variance over rv_window days.
            vrp: Variance risk premium SVIX^2 - RV^2.
            tail_spread: VIX^2 - SVIX^2, and tail_spread_z its rolling z-score.
            trigger: Entry signal.
        """
        cfg = self.config
        df = self.metrics_to_frame(metrics_history)

        df["log_ret"] = np.log(df["spot"]).diff()
        sq_ret = self.ANN_FACTOR * df["log_ret"] ** 2

        roll = df["svix"].rolling(cfg.zscore_window, min_periods=cfg.zscore_window)
        df["svix_mean"] = roll.mean()
        df["svix_z"] = (df["svix"] - df["svix_mean"]) / roll.std()
        df["svix_ema"] = df["svix"].ewm(span=cfg.ema_span, adjust=False).mean()

        df["ewma_var"] = sq_ret.ewm(alpha=1 - cfg.ewma_lambda, adjust=False).mean()
        df["rv_var"] = sq_ret.rolling(cfg.rv_window, min_periods=cfg.rv_window).mean()
        df["vrp"] = df["svix"] ** 2 - df["rv_var"]

        df["tail_spread"] = df["vix"] ** 2 - df["svix"] ** 2
        spread_roll = df["tail_spread"].rolling(cfg.zscore_window, min_periods=cfg.zscore_window)
        df["tail_spread_z"] = (df["tail_spread"] - spread_roll.mean()) / spread_roll.std()

        # Peak: SVIX was out of its recent distribution yesterday and starts to revert today
        peak = (df["svix_z"].shift(1) >= cfg.zscore_entry) & (df["svix"] < df["svix"].shift(1))
        # Confirmation against false peaks: below its short EMA, and positive short SPX momentum
        confirmed = (df["svix"] < df["svix_ema"]) & (df["spot"] > df["spot"].shift(cfg.momentum_lag))
        trigger = peak & confirmed if cfg.require_confirmation else peak
        if cfg.require_positive_vrp:
            trigger &= df["vrp"] > 0
        if cfg.tail_spread_max_z is not None:
            trigger &= df["tail_spread_z"] <= cfg.tail_spread_max_z

        df["trigger"] = trigger
        return df

    def holding_profile(self, trigger: pd.Series) -> pd.Series:
        """
        Turns the entry trigger into a holding level between 0 and 1.

        decay:    1 on each trigger, then multiplied by 0.5 ** (1 / half_life) each day.
        fixed:    1 during holding_days days from the last trigger (trigger day included).
        tranches: average of the "fixed" state over the last holding_days days, i.e. one new tranche of
                  1 / H opened each day with the current state, each held H days.
        """
        cfg = self.config
        trig = trigger.fillna(False).astype(bool).to_numpy()
        level = np.zeros(len(trig))

        if cfg.holding_mode == "decay":
            factor = 0.5 ** (1.0 / cfg.half_life)
            current = 0.0
            for i, fired in enumerate(trig):
                current = 1.0 if fired else current * factor
                if current < cfg.min_holding:
                    current = 0.0
                level[i] = current
        else:
            remaining = 0
            for i, fired in enumerate(trig):
                if fired:
                    remaining = cfg.holding_days
                level[i] = 1.0 if remaining > 0 else 0.0
                remaining = max(remaining - 1, 0)
            if cfg.holding_mode == "tranches":
                # Days before the start of the history count as empty tranches
                level = pd.Series(level).rolling(cfg.holding_days, min_periods=1).sum().to_numpy() / cfg.holding_days

        return pd.Series(level, index=trigger.index, name="holding")

    def merton_ratio(self, features: pd.DataFrame) -> pd.Series:
        """(1 / gamma) * SVIX^2 / sigma_EWMA^2, i.e. expected premium (Martin bound) over expected variance."""
        ratio = features["svix"] ** 2 / features["ewma_var"].where(features["ewma_var"] > 0)
        return (ratio / self.config.gamma).rename("merton_ratio")

    def target_weights(self, features: pd.DataFrame) -> pd.Series:
        """Final weight = holding level x Merton ratio, bounded in [0, max_weight]. Zero during warm-up."""
        holding = self.holding_profile(features["trigger"])
        sized = self.merton_ratio(features).clip(lower=0.0, upper=self.config.max_weight)
        return (holding * sized).fillna(0.0).rename("target_weight")

    def generate_signals(self, metrics_history: List[VolatilityMetrics]) -> List[TradeSignal]:
        """
        Produces one TradeSignal per observed date.

        The execution date is the next date of the history, i.e. the next day with market data, which
        skips weekends and exchange holidays. For the last date, the next business day is used.
        """
        features = self.compute_features(metrics_history)
        weights = self.target_weights(features)

        dates = features.index
        next_dates = list(dates[1:]) + [dates[-1] + pd.offsets.BDay(1)]

        signals = []
        for (date, row), execution_date, weight in zip(features.iterrows(), next_dates, weights, strict=True):
            signals.append(
                TradeSignal(
                    signal_date=date.to_pydatetime(),
                    target_execution_date=pd.Timestamp(execution_date).to_pydatetime(),
                    underlying_price_at_signal=float(row["spot"]),
                    target_weight=float(weight),
                    risk_free_rate=float(row["rate"]),
                    dividend_yield=float(row["dividend"]),
                )
            )
        return signals
