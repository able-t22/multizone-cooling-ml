
import numpy as np
import pytest

from src.excitation import (
    FanExcitation,
    ExcitationConfig,
)


def test_individual_step():

    exc = FanExcitation()

    signal = exc.individual_step_test(
        fan_index=0,
        duration=100,
        amplitude=0.8,
    )

    assert signal.shape == (100, 3)

    assert np.all(signal[:, 0] == 0.8)

    assert np.all(signal[:, 1:] == 0.0)


def test_all_fan_step_tests():

    exc = FanExcitation()

    signal = exc.sequential_step_tests(
        steps_per_fan=100,
    )

    assert signal.shape == (300, 3)

    assert np.all(signal[:100, 0] == 0.8)
    assert np.all(signal[100:200, 1] == 0.8)
    assert np.all(signal[200:, 2] == 0.8)


def test_prbs():

    exc = FanExcitation(seed=42)

    signal = exc.prbs(duration=1000)

    assert signal.shape == (1000,)

    assert set(np.unique(signal)).issubset({0.2, 0.9})


def test_independent_prbs():

    exc = FanExcitation(seed=42)

    signal = exc.independent_prbs(duration=1000)

    assert signal.shape == (1000, 3)

    assert np.all(np.isin(signal, [0.2, 0.9]))

    assert not np.array_equal(signal[:, 0], signal[:, 1])


def test_combined_excitation():

    exc = FanExcitation(seed=42)

    signal = exc.combined_excitation(
        duration=1000,
        step_duration=100,
    )

    assert signal.shape == (1000, 3)

    assert np.all((signal >= 0) & (signal <= 1))


def test_reproducibility():

    exc1 = FanExcitation(seed=123)
    exc2 = FanExcitation(seed=123)

    signal1 = exc1.independent_prbs(1000)
    signal2 = exc2.independent_prbs(1000)

    assert np.array_equal(signal1, signal2)


def test_invalid_fan_index():

    exc = FanExcitation()

    with pytest.raises(ValueError):

        exc.individual_step_test(
            fan_index=3,
            duration=100,
        )


def test_invalid_pwm():

    exc = FanExcitation()

    with pytest.raises(ValueError):

        exc.prbs(
            duration=100,
            low=0.9,
            high=0.2,
        )


def test_invalid_duration():

    exc = FanExcitation()

    with pytest.raises(ValueError):

        exc.prbs(duration=0)
