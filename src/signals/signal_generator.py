"""
Quantitative Signal Generation Engine.
Derives SPX target allocations strictly utilizing
Ian Martin's (2017) SVIX risk premium bound.
"""

from typing import List

import pandas as pd

from src.core.schemas import TradeSignal, VolatilityMetrics


class SignalGenerator:
    """
    Translates historical volatility contracts into bounded Delta-One asset allocations.
    The model combines a rolling SVIX Z-score trigger with the theoretical equity premium bound.
    """

    def _derive_target_weight(self, svix_annualized: float) -> float:
        """
        The core Alpha mathematical model.
        Maps the Martin (2017) theoretical risk premium bound to a portfolio weight.

        Formula: Premium Bound = 0.5 * (SVIX)^2

        Args:
            svix_annualized (float): The annualized SVIX value.

        Returns:
            float: The target allocation weight, strictly bounded between [-1.0, 1.0].
        """
        # Baseline allocation (k=1); scaling to be calibrated using historical SVIX data.
        premium_bound = 0.5 * svix_annualized**2
        return min(1.0, premium_bound)

    def generate_signals(self, metrics_history: List[VolatilityMetrics]) -> List[TradeSignal]:
        """
        Orchestration method. Consumes the historical sequence of VolatilityMetrics and
        yields a chronological sequence of strict TradeSignal contracts.

        Args:
            metrics_history (List[VolatilityMetrics]): Chronological list of past volatility states.

        Returns:
            List[TradeSignal]: The generated signals mapping target weights for the next business day.
        """
        # Architectural guidance for Adam:
        # 1. Convert the List[VolatilityMetrics] into a pandas DataFrame for efficient vectorized mapping.
        # 2. Iterate or vectorize over the rows to call _derive_target_weight().
        # 3. CRITICAL LIMIT CASE (Look-Ahead Bias):
        #    For a metric observed at market close on date `t`, the signal must explicitly
        #    set `target_execution_date` to the next available business day (`t + 1 BDay`).
        # 4. Extract underlying_price, risk_free_rate, and dividend_yield from the metrics.
        # 5. Instantiate a TradeSignal for each date and append it to the results list.

        df = pd.DataFrame([vars(metrics) for metrics in metrics_history])

        if df.empty:
            return []

        df = df.sort_values("date").reset_index(drop=True)

        # Causal rolling Z-score over 63 trading observations
        svix = df["svix_annualized"]
        rolling_mean = svix.rolling(window=63).mean()
        rolling_std = svix.rolling(window=63).std()
        z_score = (svix - rolling_mean) / rolling_std.where(rolling_std > 0)

        # Trigger on elevated SVIX followed by a decline
        df["trigger"] = (z_score.shift(1) >= 1.5) & (svix < svix.shift(1))

        signals = []

        for _, row in df.iterrows():
            signal_date = row["date"]
            execution_date = (pd.Timestamp(signal_date) + pd.offsets.BDay(1)).to_pydatetime()

            signal = TradeSignal(
                signal_date=signal_date,
                target_execution_date=execution_date,
                underlying_price_at_signal=row["underlying_price"],
                target_weight=(self._derive_target_weight(row["svix_annualized"]) if row["trigger"] else 0.0),
                risk_free_rate=row["risk_free_rate"],
                dividend_yield=row["dividend_yield"],
            )

            signals.append(signal)

        return signals
