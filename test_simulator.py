
from src.thermal_sim_advanced import ThermalSimulator, SimConfig

config = SimConfig(seed=42)

sim = ThermalSimulator(config)

print("Initial state:")
print(sim.get_state())

print("\nRunning simulation...")

for step in range(20):

    state = sim.step(
        fan_pwm=[0.8, 0.5, 0.7],
        workloads=[0.7, 0.5, 0.8],
        ambient_temperature=25.0,
    )

    if step % 5 == 0:

        print(
            f"Time: {state['time']:.1f}s | "
            f"True temperatures: "
            f"{state['true_temperatures'].round(3)} | "
            f"Fan RPM: "
            f"{state['fan_rpm'].round(1)}"
        )

print("\nSimulation completed.")
