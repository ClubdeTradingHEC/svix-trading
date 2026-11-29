"""Unit tests of the SVIX peak-reversion signal and its calibration tools (synthetic data, no WRDS)."""

import numpy as np
import pandas as pd
import pytest

from src.core.schemas import VolatilityMetrics
from src.signals.calibration import calibrate_gamma, estimate_half_life, post_peak_event_study, select_events
from src.signals.svix_peak import PeakSignalConfig, SVIXPeakSignalGenerator

SPIKE_DAY = 80
EXPECTED_TRIGGER = 83


def _make_history(svix, spot, dates=None, vix_spread=0.02):
    if dates is None:
        dates = pd.bdate_range("2015-01-02", periods=len(svix))
    return [
        VolatilityMetrics(
            date=d.to_pydatetime(),
            maturity_days=30.0,
            is_interpolated=True,
            underlying_price=float(s0),
            risk_free_rate=0.02,
            dividend_yield=0.015,
            svix_annualized=float(sv),
            vix_annualized=float(sv + vix_spread),
            min_strike_used=1000.0,
            max_strike_used=8000.0,
            integration_points=100,
        )
        for d, s0, sv in zip(dates, spot, svix, strict=True)
    ]


def _spike_svix(n=120):
    """Calm SVIX around 15%, a spike to 40% on SPIKE_DAY, then a fast reversion."""
    svix = 0.15 + 0.002 * np.sin(np.arange(n))
    svix[SPIKE_DAY : SPIKE_DAY + 6] = [0.40, 0.38, 0.30, 0.22, 0.20, 0.18]
    return svix


def _rising_spot(n=120):
    return 4000 * np.exp(0.0005 * np.arange(n))


# ==========================================
# Configuration
# ==========================================
@pytest.mark.parametrize(
    "kwargs",
    [{"holding_mode": "other"}, {"gamma": 0.0}, {"half_life": -1.0}, {"ewma_lambda": 1.0}, {"max_weight": 1.5}],
)
def test_config_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        PeakSignalConfig(**kwargs)


def test_metrics_history_must_be_valid():
    gen = SVIXPeakSignalGenerator()
    with pytest.raises(ValueError):
        gen.compute_features([])
    history = _make_history(_spike_svix()[:5], _rising_spot(5))
    with pytest.raises(ValueError):
        gen.compute_features(history + history[-1:])  # duplicate date


# ==========================================
# Features and trigger
# ==========================================
def test_features_are_causal():
    """Adding future observations must not change any feature of the past."""
    history = _make_history(_spike_svix(), _rising_spot())
    gen = SVIXPeakSignalGenerator()
    full = gen.compute_features(history)
    truncated = gen.compute_features(history[:90])
    pd.testing.assert_frame_equal(full.iloc[:90], truncated)


def test_trigger_fires_once_after_the_peak_is_confirmed():
    features = SVIXPeakSignalGenerator().compute_features(_make_history(_spike_svix(), _rising_spot()))
    fired = np.flatnonzero(features["trigger"].to_numpy())
    # Not on the spike itself (no reversal yet), nor while SVIX stays above its EMA: on the first confirmed day
    assert list(fired) == [EXPECTED_TRIGGER]
    assert features["svix_z"].iloc[EXPECTED_TRIGGER - 1] >= 1.5


def test_no_trigger_with_negative_spx_momentum():
    spot = _rising_spot()
    spot[EXPECTED_TRIGGER - 2 :] = spot[EXPECTED_TRIGGER - 2] * np.exp(-0.01 * np.arange(1, len(spot) - EXPECTED_TRIGGER + 3))
    features = SVIXPeakSignalGenerator().compute_features(_make_history(_spike_svix(), spot))
    assert not features["trigger"].iloc[EXPECTED_TRIGGER]


def test_confirmation_can_be_disabled():
    history = _make_history(_spike_svix(), _rising_spot())
    features = SVIXPeakSignalGenerator(PeakSignalConfig(require_confirmation=False)).compute_features(history)
    # Without confirmation, the entry happens on the first reversal day after the spike
    assert features["trigger"].iloc[SPIKE_DAY + 1]


def test_vrp_filter_blocks_entries_when_realized_variance_is_higher():
    returns = 0.05 * (-1.0) ** np.arange(120)  # very volatile SPX: RV^2 >> SVIX^2
    returns[EXPECTED_TRIGGER] = 0.06  # keeps the 2-day momentum positive on the trigger day
    spot = 4000 * np.exp(np.cumsum(returns))
    history = _make_history(_spike_svix(), spot)

    with_filter = SVIXPeakSignalGenerator(PeakSignalConfig(require_positive_vrp=True)).compute_features(history)
    without = SVIXPeakSignalGenerator(PeakSignalConfig(require_positive_vrp=False)).compute_features(history)
    assert with_filter["vrp"].iloc[EXPECTED_TRIGGER] < 0
    assert without["trigger"].iloc[EXPECTED_TRIGGER] and not with_filter["trigger"].any()


def test_tail_spread_filter_can_block_entries():
    history = _make_history(_spike_svix(), _rising_spot())
    features = SVIXPeakSignalGenerator(PeakSignalConfig(tail_spread_max_z=-100.0)).compute_features(history)
    assert not features["trigger"].any()


# ==========================================
# Holding profiles
# ==========================================
def _trigger(n, positions):
    trig = pd.Series(False, index=pd.bdate_range("2020-01-01", periods=n))
    trig.iloc[positions] = True
    return trig


def test_decay_profile_halves_after_one_half_life():
    gen = SVIXPeakSignalGenerator(PeakSignalConfig(holding_mode="decay", half_life=10.0, min_holding=0.0))
    level = gen.holding_profile(_trigger(60, [5]))
    assert level.iloc[:5].eq(0).all() and level.iloc[5] == 1.0
    assert level.iloc[15] == pytest.approx(0.5) and level.iloc[25] == pytest.approx(0.25)


def test_decay_profile_resets_on_new_trigger_and_closes_small_positions():
    gen = SVIXPeakSignalGenerator(PeakSignalConfig(holding_mode="decay", half_life=2.0, min_holding=0.05))
    level = gen.holding_profile(_trigger(40, [0, 3]))
    assert level.iloc[3] == 1.0
    assert level.iloc[-1] == 0.0  # 0.5 ** (36 / 2) < 5%: position closed


def test_fixed_profile_holds_exactly_h_days():
    gen = SVIXPeakSignalGenerator(PeakSignalConfig(holding_mode="fixed", holding_days=21))
    level = gen.holding_profile(_trigger(60, [5]))
    assert level.iloc[5:26].eq(1).all() and level.iloc[26:].eq(0).all() and level.iloc[:5].eq(0).all()


def test_tranches_profile_ramps_in_and_out():
    gen = SVIXPeakSignalGenerator(PeakSignalConfig(holding_mode="tranches", holding_days=4))
    level = gen.holding_profile(_trigger(20, [2]))
    np.testing.assert_allclose(level.iloc[2:10].to_numpy(), [0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25, 0.0])


# ==========================================
# Sizing and signals
# ==========================================
def test_target_weight_is_merton_ratio_times_holding():
    cfg = PeakSignalConfig(gamma=4.0)
    gen = SVIXPeakSignalGenerator(cfg)
    features = gen.compute_features(_make_history(_spike_svix(), _rising_spot()))
    weights = gen.target_weights(features)
    holding = gen.holding_profile(features["trigger"])
    expected = (holding * (features["svix"] ** 2 / features["ewma_var"] / 4.0).clip(0, 1)).fillna(0)

    pd.testing.assert_series_equal(weights, expected, check_names=False)
    assert weights.iloc[:EXPECTED_TRIGGER].eq(0).all()
    assert weights.iloc[EXPECTED_TRIGGER] > 0
    assert weights.between(0, cfg.max_weight).all()


def test_generate_signals_executes_on_next_available_trading_day():
    dates = pd.bdate_range("2015-01-02", periods=121).delete(100)  # a market holiday is missing from the data
    history = _make_history(_spike_svix(), _rising_spot(), dates=dates)
    signals = SVIXPeakSignalGenerator().generate_signals(history)

    assert len(signals) == len(history)
    for current, nxt in zip(signals[:-1], signals[1:]):
        assert current.target_execution_date == nxt.signal_date  # next date with market data
    assert signals[99].target_execution_date == dates[100].to_pydatetime()  # the holiday is skipped
    assert signals[-1].target_execution_date == (dates[-1] + pd.offsets.BDay(1)).to_pydatetime()

    assert signals[0].underlying_price_at_signal == history[0].underlying_price
    assert signals[0].risk_free_rate == 0.02 and signals[0].dividend_yield == 0.015
    assert all(0.0 <= s.target_weight <= 1.0 for s in signals)
    assert signals[EXPECTED_TRIGGER].target_weight > 0


# ==========================================
# Calibration
# ==========================================
def _event_features(half_life=10.0, n=100, event=10):
    index = pd.bdate_range("2012-01-02", periods=n)
    h = np.arange(n) - event
    svix = np.where(h >= 0, 0.15 + 0.20 * 0.5 ** (np.maximum(h, 0) / half_life), 0.15)
    trigger = pd.Series(False, index=index)
    trigger.iloc[event] = True
    return pd.DataFrame(
        {
            "svix": svix,
            "svix_mean": 0.15,
            "log_ret": 0.001,
            "rate": 0.0,
            "dividend": 0.0,
            "trigger": trigger,
        },
        index=index,
    )


def test_event_study_recovers_known_half_life_and_returns():
    features = _event_features(half_life=10.0)
    svix_path, excess = post_peak_event_study(features, horizon=40)

    assert len(svix_path) == 1 and svix_path.iloc[0, 0] == pytest.approx(1.0)
    assert estimate_half_life(svix_path) == pytest.approx(10.0)
    assert excess.iloc[0, 0] == 0.0 and excess.iloc[0, 21] == pytest.approx(0.021)


def test_event_study_drops_events_without_full_window():
    features = _event_features(event=90)
    svix_path, _ = post_peak_event_study(features, horizon=40)
    assert svix_path.empty


def test_select_events_removes_clustered_triggers():
    events = select_events(_trigger(60, [5, 10, 30, 40]), min_gap=21)
    assert list(events) == list(pd.bdate_range("2020-01-01", periods=60)[[5, 30]])


def test_calibrate_gamma_scales_with_target_volatility():
    gen = SVIXPeakSignalGenerator()
    returns = 0.01 * np.sin(np.arange(120))
    features = gen.compute_features(_make_history(_spike_svix(), 4000 * np.exp(np.cumsum(returns))))
    holding = pd.Series(1.0, index=features.index)
    gamma_10 = calibrate_gamma(features, holding, target_vol=0.10)
    assert gamma_10 > 0
    assert calibrate_gamma(features, holding, target_vol=0.20) == pytest.approx(gamma_10 / 2)
