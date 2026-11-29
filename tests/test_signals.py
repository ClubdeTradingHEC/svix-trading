from datetime import datetime

import pandas as pd
import pytest

from src.core.schemas import VolatilityMetrics
from src.signals.signal_generator import SignalGenerator


def test_derive_target_weight():
    generator = SignalGenerator()

    # Standard SVIX value
    assert generator._derive_target_weight(0.20) == pytest.approx(0.02)

    # Zero volatility
    assert generator._derive_target_weight(0.0) == 0.0

    # Allocation capped at 100%
    assert generator._derive_target_weight(2.0) == 1.0


def _build_metrics_history(svix_values):
    # Build synthetic historical volatility metrics
    dates = pd.bdate_range(start="2026-06-01", periods=len(svix_values))

    return [
        VolatilityMetrics(
            date=date.to_pydatetime(),
            maturity_days=30.0,
            is_interpolated=True,
            underlying_price=5000.0,
            risk_free_rate=0.05,
            dividend_yield=0.01,
            svix_annualized=value,
            vix_annualized=value + 0.05,
            min_strike_used=4500.0,
            max_strike_used=5500.0,
            integration_points=100,
        )
        for date, value in zip(dates, svix_values)
    ]


def test_generate_signals():
    generator = SignalGenerator()
    history = _build_metrics_history([0.18, 0.20, 0.22] * 21 + [0.35, 0.30])

    signals = generator.generate_signals(history)
    # Verify daily signal coverage
    assert len(signals) == len(history)

    # Keep only active allocation signals
    signals = [s for s in signals if s.target_weight > 0]

    # Verify signal generation and allocation
    assert len(signals) == 1
    assert signals[0].target_weight == pytest.approx(0.045)

    # Verify next business day execution
    assert signals[0].signal_date == datetime(2026, 8, 28)
    assert signals[0].target_execution_date == datetime(2026, 8, 31)

    # Verify market data propagation
    assert signals[0].underlying_price_at_signal == 5000.0
    assert signals[0].risk_free_rate == 0.05
    assert signals[0].dividend_yield == 0.01


def test_no_signal_without_decline():
    generator = SignalGenerator()
    history = _build_metrics_history([0.18, 0.20, 0.22] * 21 + [0.35, 0.40])

    signals = generator.generate_signals(history)

    assert len(signals) == len(history)
    assert all(s.target_weight == 0.0 for s in signals)


def test_no_signal_below_threshold():
    generator = SignalGenerator()
    history = _build_metrics_history([0.18, 0.20, 0.22] * 21 + [0.21, 0.19])

    signals = generator.generate_signals(history)

    assert len(signals) == len(history)
    assert all(s.target_weight == 0.0 for s in signals)


def test_insufficient_history():
    generator = SignalGenerator()
    history = _build_metrics_history([0.35, 0.30])

    signals = generator.generate_signals(history)

    assert len(signals) == len(history)
    assert all(s.target_weight == 0.0 for s in signals)


def test_signal_causality():
    generator = SignalGenerator()
    values = [0.18, 0.20, 0.22] * 21 + [0.35, 0.30]

    original = generator.generate_signals(_build_metrics_history(values))
    extended = generator.generate_signals(_build_metrics_history(values + [0.40, 0.35]))

    # Future observations must not alter past signals
    assert len(original) == len(values)
    assert extended[: len(original)] == original


def test_position_exit():
    generator = SignalGenerator()
    history = _build_metrics_history([0.18, 0.20, 0.22] * 21 + [0.35, 0.30, 0.32])

    signals = generator.generate_signals(history)

    # Verify entry on SVIX decline
    assert signals[-2].target_weight == pytest.approx(0.045)

    # Verify zero allocation when trigger conditions are no longer met
    assert signals[-1].target_weight == 0.0
