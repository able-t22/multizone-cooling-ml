
import numpy as np
import pytest

from src.thermal_sim_advanced import ThermalSimulator, SimConfig


def make_config(**kwargs):

    defaults = {
        "seed": 42,
        "temperature_noise_std": 0.0,
        "fan_rpm_noise_std": 0.0,
    }

    defaults.update(kwargs)

    return SimConfig(**defaults)


# ============================================================
# TEST 1: INITIALIZATION
# ============================================================

def test_initialization():

    sim = ThermalSimulator(make_config())

    assert sim.true_temp.shape == (3,)
    assert sim.measured_temp.shape == (3,)
    assert sim.fan_rpm.shape == (3,)

    assert np.all(sim.fan_rpm == 0)

    assert sim.step_count == 0


# ============================================================
# TEST 2: FAN STARTUP AND ACCELERATION
# ============================================================

def test_fan_acceleration():

    sim = ThermalSimulator(make_config())

    sim.step(
        fan_pwm=[1.0, 0.0, 0.0],
        workloads=[0.0, 0.0, 0.0],
    )

    assert sim.fan_rpm[0] > 0

    assert sim.fan_rpm[0] < sim.fan_max_rpm[0]

    assert sim.fan_rpm[1] == 0
    assert sim.fan_rpm[2] == 0


# ============================================================
# TEST 3: FAN SHUTDOWN
# ============================================================

def test_fan_shutdown():

    sim = ThermalSimulator(make_config())

    for _ in range(30):

        sim.step(
            fan_pwm=[1.0, 1.0, 1.0],
            workloads=[0.0, 0.0, 0.0],
        )

    rpm_before = sim.fan_rpm.copy()

    sim.step(
        fan_pwm=[0.0, 0.0, 0.0],
        workloads=[0.0, 0.0, 0.0],
    )

    assert np.all(sim.fan_rpm < rpm_before)


# ============================================================
# TEST 4: SUDDEN FAN STALL
# ============================================================

def test_sudden_fan_stall():

    sim = ThermalSimulator(make_config())

    for _ in range(20):

        sim.step(
            fan_pwm=[1.0, 1.0, 1.0],
            workloads=[0.0, 0.0, 0.0],
        )

    sim.set_fan_failure(
        fan_index=0,
        mode="stall",
    )

    state = sim.step(
        fan_pwm=[1.0, 1.0, 1.0],
        workloads=[0.0, 0.0, 0.0],
    )

    assert state["fan_rpm"][0] == 0

    assert state["fault_modes"][0] == "stall"


# ============================================================
# TEST 5: FAN DEGRADATION
# ============================================================

def test_fan_degradation():

    sim = ThermalSimulator(
        make_config(
            fan_tau_accel=(0.1, 0.1, 0.1),
            fan_tau_startup=(0.1, 0.1, 0.1),
        )
    )

    for _ in range(30):

        sim.step(
            fan_pwm=[1.0, 0.0, 0.0],
            workloads=[0.0, 0.0, 0.0],
        )

    normal_rpm = sim.fan_rpm[0]

    sim.set_fan_failure(
        fan_index=0,
        mode="degradation",
        degradation_factor=0.5,
    )

    for _ in range(30):

        sim.step(
            fan_pwm=[1.0, 0.0, 0.0],
            workloads=[0.0, 0.0, 0.0],
        )

    assert sim.fan_rpm[0] < normal_rpm

    assert sim.faults[0]["mode"] == "degradation"


# ============================================================
# TEST 6: AUTOMATIC RECOVERY
# ============================================================

def test_automatic_recovery():

    sim = ThermalSimulator(make_config())

    sim.set_fan_failure(
        fan_index=1,
        mode="stall",
        duration_steps=3,
    )

    for _ in range(3):

        sim.step(
            fan_pwm=[0.0, 1.0, 0.0],
            workloads=[0.0, 0.0, 0.0],
        )

    assert sim.faults[1]["mode"] is None

    # Fan can start operating again after recovery.
    sim.step(
        fan_pwm=[0.0, 1.0, 0.0],
        workloads=[0.0, 0.0, 0.0],
    )

    assert sim.fan_rpm[1] > 0


# ============================================================
# TEST 7: THERMAL COOLING RESPONSE
# ============================================================

def test_fan_cools_its_connected_zone():

    coupling = (
        (0.5, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    )

    config = make_config(
        thermal_tau=(20.0, 20.0, 20.0),
        heat_gain=(0.0, 0.0, 0.0),
        thermal_coupling=coupling,
        fan_zone_delays=(
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ),
        fan_tau_startup=(0.1, 0.1, 0.1),
        initial_temperatures=(35.0, 35.0, 35.0),
    )

    sim_on = ThermalSimulator(config)

    sim_off = ThermalSimulator(config)

    for _ in range(30):

        sim_on.step(
            fan_pwm=[1.0, 0.0, 0.0],
            workloads=[0.0, 0.0, 0.0],
        )

        sim_off.step(
            fan_pwm=[0.0, 0.0, 0.0],
            workloads=[0.0, 0.0, 0.0],
        )

    assert (
        sim_on.true_temp[0]
        < sim_off.true_temp[0]
    )


# ============================================================
# TEST 8: CROSS-ZONE COUPLING
# ============================================================

def test_cross_zone_cooling():

    coupling = (
        (0.0, 0.0, 0.0),
        (0.3, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    )

    config = make_config(
        thermal_tau=(20.0, 20.0, 20.0),
        heat_gain=(0.0, 0.0, 0.0),
        thermal_coupling=coupling,
        fan_zone_delays=(
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ),
        fan_tau_startup=(0.1, 0.1, 0.1),
        initial_temperatures=(35.0, 35.0, 35.0),
    )

    sim_on = ThermalSimulator(config)

    sim_off = ThermalSimulator(config)

    for _ in range(30):

        sim_on.step(
            fan_pwm=[1.0, 0.0, 0.0],
            workloads=[0.0, 0.0, 0.0],
        )

        sim_off.step(
            fan_pwm=[0.0, 0.0, 0.0],
            workloads=[0.0, 0.0, 0.0],
        )

    # Fan 1 must also cool Zone 2.
    assert (
        sim_on.true_temp[1]
        < sim_off.true_temp[1]
    )


# ============================================================
# TEST 9: FAN-TO-ZONE TRANSPORT DELAY
# ============================================================

def test_fan_zone_delay():

    coupling = (
        (0.5, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    )

    config = make_config(
        dt=1.0,
        thermal_tau=(20.0, 20.0, 20.0),
        heat_gain=(0.0, 0.0, 0.0),
        thermal_coupling=coupling,
        fan_zone_delays=(
            (2.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ),
        fan_tau_startup=(0.1, 0.1, 0.1),
        initial_temperatures=(35.0, 35.0, 35.0),
    )

    sim_on = ThermalSimulator(config)

    sim_off = ThermalSimulator(config)

    for _ in range(2):

        sim_on.step(
            fan_pwm=[1.0, 0.0, 0.0],
            workloads=[0.0, 0.0, 0.0],
        )

        sim_off.step(
            fan_pwm=[0.0, 0.0, 0.0],
            workloads=[0.0, 0.0, 0.0],
        )

    # A two-second delay means the first two steps
    # must not yet contain the fan's cooling effect.
    assert np.isclose(
        sim_on.true_temp[0],
        sim_off.true_temp[0],
    )

    sim_on.step(
        fan_pwm=[1.0, 0.0, 0.0],
        workloads=[0.0, 0.0, 0.0],
    )

    sim_off.step(
        fan_pwm=[0.0, 0.0, 0.0],
        workloads=[0.0, 0.0, 0.0],
    )

    assert sim_on.true_temp[0] < sim_off.true_temp[0]


# ============================================================
# TEST 10: REPRODUCIBILITY
# ============================================================

def test_reproducibility():

    config = SimConfig(seed=123)

    sim1 = ThermalSimulator(config)

    sim2 = ThermalSimulator(config)

    for _ in range(50):

        state1 = sim1.step(
            fan_pwm=[0.5, 0.7, 0.9],
            workloads=[0.3, 0.5, 0.8],
        )

        state2 = sim2.step(
            fan_pwm=[0.5, 0.7, 0.9],
            workloads=[0.3, 0.5, 0.8],
        )

    assert np.allclose(
        state1["true_temperatures"],
        state2["true_temperatures"],
    )

    assert np.allclose(
        state1["measured_temperatures"],
        state2["measured_temperatures"],
    )


# ============================================================
# TEST 11: LONG-TERM NUMERICAL STABILITY
# ============================================================

def test_numerical_stability():

    sim = ThermalSimulator(make_config())

    for _ in range(2000):

        state = sim.step(
            fan_pwm=[0.8, 0.6, 0.9],
            workloads=[0.9, 0.7, 0.8],
        )

        assert np.all(
            np.isfinite(state["true_temperatures"])
        )

        assert np.all(
            np.isfinite(state["fan_rpm"])
        )

        assert np.all(state["fan_rpm"] >= 0)

        assert np.all(
            state["fan_rpm"] <= sim.fan_max_rpm
        )


# ============================================================
# TEST 12: INVALID INPUT HANDLING
# ============================================================

def test_invalid_fan_commands():

    sim = ThermalSimulator(make_config())

    with pytest.raises(ValueError):

        sim.step(
            fan_pwm=[1.5, 0.0, 0.0],
            workloads=[0.0, 0.0, 0.0],
        )

    with pytest.raises(ValueError):

        sim.step(
            fan_pwm=[0.0, 0.0, 0.0],
            workloads=[0.0, 1.5, 0.0],
        )

    with pytest.raises(ValueError):

        sim.step(
            fan_pwm=[0.0, 0.0],
            workloads=[0.0, 0.0, 0.0],
        )


# ============================================================
# TEST 13: INVALID CONFIGURATION
# ============================================================

def test_invalid_configuration():

    with pytest.raises(ValueError):

        SimConfig(dt=0)

    with pytest.raises(ValueError):

        SimConfig(
            thermal_coupling=((0.1, 0.2),)
        )

    with pytest.raises(ValueError):

        SimConfig(
            thermal_tau=(100.0, -10.0, 100.0)
        )
