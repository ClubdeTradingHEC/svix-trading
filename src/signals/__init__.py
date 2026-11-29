"""
Alpha Signals Module.
Exposes the quantitative strategies leveraging the Martin (2017) bounds and variance dispersion.
"""

from src.signals.signal_generator import SignalGenerator
from src.signals.svix_peak import PeakSignalConfig, SVIXPeakSignalGenerator

__all__ = ["SignalGenerator", "PeakSignalConfig", "SVIXPeakSignalGenerator"]
