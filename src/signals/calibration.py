"""
Calibration tools for the SVIX peak-reversion signal.

The half-life of the holding profile comes from an event study after SVIX peaks (speed of the SVIX mean
reversion and cumulative SPX excess return over 1 to 40 days) rather than from the backtest Sharpe ratio.
Use in-sample data only.
"""

from typing import Optional, Tuple

import numpy as np
import pandas as pd

ANN_FACTOR = 252


def select_events(trigger: pd.Series, min_gap: int = 21) -> pd.DatetimeIndex:
    """
    Keeps the first trigger of each cluster: a trigger is dropped if it occurs less than min_gap trading
    days after the previous kept event, so that event windows do not overlap.
    """
    fired = np.flatnonzero(trigger.fillna(False).astype(bool).to_numpy())
    kept, last = [], -np.inf
    for pos in fired:
        if pos - last >= min_gap:
            kept.append(pos)
            last = pos
    return trigger.index[kept]


def post_peak_event_study(
    features: pd.DataFrame,
    events: Optional[pd.DatetimeIndex] = None,
    horizon: int = 40,
    min_gap: int = 21,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Event study after each SVIX peak.

    Args:
        features: Output of SVIXPeakSignalGenerator.compute_features.
        events: Event dates. Defaults to the triggers of features, de-clustered with min_gap.
        horizon: Number of trading days studied after each event.
        min_gap: Minimum spacing between events when they are taken from the triggers.

    Returns:
        svix_path: Remaining SVIX excess over its rolling mean, normalized to 1 at the event:
            (SVIX(t+h) - mean(t)) / (SVIX(t) - mean(t)), for h = 0..horizon.
        excess_return: Cumulative SPX excess log return (price + dividends - risk-free rate) from the
            close of t to the close of t+h, for h = 0..horizon.
        One row per event with a full window; events too close to the end of the sample are dropped.
    """
    if events is None:
        events = select_events(features["trigger"], min_gap)

    svix = features["svix"].to_numpy()
    svix_mean = features["svix_mean"].to_numpy()
    daily_excess = (features["log_ret"] + (features["dividend"].shift(1) - features["rate"].shift(1)) / ANN_FACTOR).to_numpy()

    paths, returns, dates = [], [], []
    for date in events:
        pos = features.index.get_loc(date)
        gap = svix[pos] - svix_mean[pos]
        if pos + horizon >= len(features) or not np.isfinite(gap) or gap <= 0:
            continue
        window = slice(pos, pos + horizon + 1)
        paths.append((svix[window] - svix_mean[pos]) / gap)
        returns.append(np.r_[0.0, np.cumsum(daily_excess[pos + 1 : pos + horizon + 1])])
        dates.append(date)

    columns = pd.RangeIndex(horizon + 1, name="h")
    index = pd.DatetimeIndex(dates, name="event")
    return pd.DataFrame(paths, index=index, columns=columns), pd.DataFrame(returns, index=index, columns=columns)


def estimate_half_life(svix_path: pd.DataFrame, max_horizon: Optional[int] = None) -> float:
    """
    Half-life (trading days) of the average SVIX reversion after a peak.

    Fits ln m(h) = b * h through the origin on the average normalized path m(h), over the horizons where
    m(h) > 0, and returns ln(0.5) / b. Returns inf if no reversion is detected.
    """
    mean_path = svix_path.mean()
    if max_horizon is not None:
        mean_path = mean_path.loc[:max_horizon]
    h = mean_path.index.to_numpy(dtype=float)
    keep = (h > 0) & (mean_path.to_numpy() > 0)
    if keep.sum() < 2:
        raise ValueError("Not enough positive points to fit the decay.")
    h, log_m = h[keep], np.log(mean_path.to_numpy()[keep])
    slope = float((h * log_m).sum() / (h**2).sum())
    return float(np.log(0.5) / slope) if slope < 0 else float("inf")


def calibrate_gamma(features: pd.DataFrame, holding: pd.Series, target_vol: float = 0.10) -> float:
    """
    Risk aversion gamma such that the strategy's annualized volatility on invested days equals target_vol.

    With w = holding * (1 / gamma) * SVIX^2 / sigma_EWMA^2, the strategy volatility scales as 1 / gamma
    (ignoring the max_weight cap), so gamma = vol(gamma = 1) / target_vol. The position decided at t earns
    the SPX return from t to t+1.
    """
    unit_weight = holding * features["svix"] ** 2 / features["ewma_var"].where(features["ewma_var"] > 0)
    strategy_ret = (unit_weight.shift(1) * features["log_ret"]).where(unit_weight.shift(1) > 0).dropna()
    if len(strategy_ret) < 2:
        raise ValueError("Not enough invested days to calibrate gamma.")
    return float(strategy_ret.std() * np.sqrt(ANN_FACTOR) / target_vol)
