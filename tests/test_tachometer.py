import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tachometer import TachometerMonitor  # noqa: E402


def test_tachometer_fault_requires_consecutive_mismatch_samples():
    monitor = TachometerMonitor(2, fault_debounce=3, recovery_debounce=2)
    assert monitor.update([80, 80], [2400, 0]).faulted == (False, False)
    assert monitor.update([80, 80], [2400, 0]).faulted == (False, False)
    status = monitor.update([80, 80], [2400, 0])
    assert status.faulted == (False, True)
    assert status.mismatch_counts == (0, 3)


def test_tachometer_fault_recovers_only_after_healthy_debounce():
    monitor = TachometerMonitor(1, fault_debounce=2, recovery_debounce=3)
    monitor.update([100], [0])
    assert monitor.update([100], [0]).faulted == (True,)
    assert monitor.update([100], [3000]).faulted == (True,)
    assert monitor.update([100], [3000]).faulted == (True,)
    assert monitor.update([100], [3000]).faulted == (False,)


def test_low_command_does_not_create_a_fault():
    monitor = TachometerMonitor(1, minimum_command_pwm=20, fault_debounce=1)
    assert monitor.update([0], [0]).faulted == (False,)


def test_tachometer_rejects_invalid_measurements():
    monitor = TachometerMonitor(2)
    with pytest.raises(ValueError):
        monitor.update([50], [1000])
    with pytest.raises(ValueError):
        monitor.update([50, 50], [1000, -1])



def test_uncommanded_fan_does_not_accumulate_recovery_evidence():
    monitor = TachometerMonitor(1, fault_debounce=2, recovery_debounce=3)
    monitor.update([100], [0])
    assert monitor.update([100], [0]).faulted == (True,)

    for _ in range(10):
        status = monitor.update([0], [0])

    assert status.faulted == (True,)
    assert status.healthy_counts == (0,)
