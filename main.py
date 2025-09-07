"""
Main module for comparing Mesa-based, Numpy-based, and JAX-based epidemic models.
"""

import time
from mesaabm.logging_config import get_logger

# Import epidemic model implementations

import jax
import jax.numpy as jnp
import yaml

from mesaabm.epidemic_model import EpidemicModel, EpidemicParameters, HealthState
from mesaabm.numpy_epidemic_model import NumpyEpidemicModel, NumpyEpidemicParameters
from mesaabm.jax_epidemic_model import JaxEpidemicModel, JaxEpidemicParameters

# Set up fancy logging
logger = get_logger(__name__)


CONFIG_FILE = "config.yaml"

with open(CONFIG_FILE, "r") as f:
    config = yaml.safe_load(f)


def run_mesa_simulation():
    """Run the Mesa-based epidemic simulation."""
    logger.info("🎯 Starting Mesa-based SIRS Epidemic Simulation!")

    # Create epidemic parameters
    epidemic_params = EpidemicParameters(
        base_infection_prob=config["parameters"]["epidemic_params"][
            "base_infection_prob"
        ],
        max_infection_distance=config["parameters"]["epidemic_params"][
            "max_infection_distance"
        ],
        recovery_prob=config["parameters"]["epidemic_params"]["recovery_prob"],
        immunity_loss_prob=config["parameters"]["epidemic_params"][
            "immunity_loss_prob"
        ],
        initial_infected_fraction=config["parameters"]["epidemic_params"][
            "initial_infected_fraction"
        ],
    )

    # Track timing
    start_time = time.time()

    model = EpidemicModel(
        num_agents=config["parameters"]["num_agents"],
        size=config["parameters"]["grid_size"],
        seed=config["parameters"]["seed"],
        epidemic_params=epidemic_params,
    )

    logger.info("🏁 Beginning Mesa simulation steps...")
    for step_num in range(1, config["parameters"]["timesteps"] + 1):
        logger.info(f"🔄 Step {step_num}/{config['parameters']['timesteps']}")
        model.step()

        # Check if epidemic has ended
        state_counts = model.get_state_counts()
        if state_counts[HealthState.INFECTED] == 0:
            logger.info("🎊 Epidemic has ended - no infected agents remaining!")
            break

    end_time = time.time()
    execution_time = end_time - start_time

    logger.info("🎊 Mesa simulation completed!")

    # Final statistics
    final_counts = model.get_state_counts()
    logger.info(
        f"📈 Mesa Final state: {final_counts[HealthState.SUSCEPTIBLE]} Susceptible, "
        f"{final_counts[HealthState.INFECTED]} Infected, "
        f"{final_counts[HealthState.RECOVERED]} Recovered"
    )
    logger.info(f"⏱️ Mesa execution time: {execution_time:.3f} seconds")

    return final_counts, execution_time


def run_numpy_simulation():
    """Run the Numpy-based epidemic simulation."""
    logger.info("🧮 Starting Numpy-based SIRS Epidemic Simulation!")

    # Create epidemic parameters (matching Mesa parameters)
    numpy_params = NumpyEpidemicParameters(
        base_infection_prob=config["parameters"]["epidemic_params"][
            "base_infection_prob"
        ],
        max_infection_distance=config["parameters"]["epidemic_params"][
            "max_infection_distance"
        ],
        recovery_prob=config["parameters"]["epidemic_params"]["recovery_prob"],
        immunity_loss_prob=config["parameters"]["epidemic_params"][
            "immunity_loss_prob"
        ],
        initial_infected_fraction=config["parameters"]["epidemic_params"][
            "initial_infected_fraction"
        ],
    )

    # Track timing
    start_time = time.time()

    numpy_model = NumpyEpidemicModel(
        num_agents=config["parameters"]["num_agents"],
        grid_size=config["parameters"]["grid_size"],
        seed=config["parameters"]["seed"],
        epidemic_params=numpy_params,
    )

    # Run simulation
    history = numpy_model.run_simulation(num_steps=config["parameters"]["timesteps"])

    end_time = time.time()
    execution_time = end_time - start_time

    final_counts = numpy_model.get_state_counts()
    logger.info(f"⏱️ Numpy execution time: {execution_time:.3f} seconds")

    return final_counts, execution_time, history


def run_jax_simulation():
    """Run the JAX-based epidemic simulation."""
    logger.info("⚡ Starting JAX-based SIRS Epidemic Simulation!")

    # Create epidemic parameters (matching Mesa parameters)
    jax_params = JaxEpidemicParameters(
        base_infection_prob=config["parameters"]["epidemic_params"][
            "base_infection_prob"
        ],
        max_infection_distance=config["parameters"]["epidemic_params"][
            "max_infection_distance"
        ],
        recovery_prob=config["parameters"]["epidemic_params"]["recovery_prob"],
        immunity_loss_prob=config["parameters"]["epidemic_params"][
            "immunity_loss_prob"
        ],
        initial_infected_fraction=config["parameters"]["epidemic_params"][
            "initial_infected_fraction"
        ],
    )

    # Track timing
    start_time = time.time()

    jax_model = JaxEpidemicModel(
        num_agents=config["parameters"]["num_agents"],
        grid_size=config["parameters"]["grid_size"],
        seed=config["parameters"]["seed"],
        epidemic_params=jax_params,
    )

    # Run simulation
    history = jax_model.run_simulation(num_steps=config["parameters"]["timesteps"])

    end_time = time.time()
    execution_time = end_time - start_time

    final_counts = jax_model.get_state_counts()
    logger.info(f"⏱️ JAX execution time: {execution_time:.3f} seconds")

    return final_counts, execution_time, history


def compare_implementations():
    """Compare Mesa, Numpy, and JAX implementations."""
    logger.info("🔬 Comparing Mesa vs Numpy vs JAX Epidemic Model Implementations")
    logger.info("=" * 70)

    # Run Mesa simulation
    mesa_final, mesa_time = run_mesa_simulation()

    logger.info("=" * 70)

    # Run Numpy simulation
    numpy_final, numpy_time, numpy_history = run_numpy_simulation()

    logger.info("=" * 70)

    # Run JAX simulation
    jax_final, jax_time, jax_history = run_jax_simulation()

    logger.info("=" * 70)
    logger.info("📊 PERFORMANCE COMPARISON")
    logger.info("=" * 70)

    # Performance comparison
    numpy_speedup = mesa_time / numpy_time if numpy_time > 0 else float("inf")
    jax_speedup = mesa_time / jax_time if jax_time > 0 else float("inf")
    jax_vs_numpy = numpy_time / jax_time if jax_time > 0 else float("inf")

    logger.info(f"⏱️ Mesa execution time:  {mesa_time:.4f} seconds")
    logger.info(f"⏱️ Numpy execution time: {numpy_time:.4f} seconds")
    logger.info(f"⏱️ JAX execution time:   {jax_time:.4f} seconds")
    logger.info("")
    logger.info(f"🚀 Numpy speedup (vs Mesa):  {numpy_speedup:.2f}x")
    logger.info(f"⚡ JAX speedup (vs Mesa):    {jax_speedup:.2f}x")
    logger.info(f"🔥 JAX speedup (vs Numpy):  {jax_vs_numpy:.2f}x")

    logger.info("")
    logger.info("📈 FINAL POPULATION STATES")
    logger.info("=" * 35)
    logger.info(
        f"Mesa  - S: {mesa_final[HealthState.SUSCEPTIBLE]}, I: {mesa_final[HealthState.INFECTED]}, R: {mesa_final[HealthState.RECOVERED]}"
    )
    logger.info(
        f"Numpy - S: {numpy_final['S']}, I: {numpy_final['I']}, R: {numpy_final['R']}"
    )
    logger.info(
        f"JAX   - S: {jax_final['S']}, I: {jax_final['I']}, R: {jax_final['R']}"
    )

    logger.info("=" * 70)

    logger.info("Used Jax devices: ")
    logger.info(jax.devices())

    # Verify GPU usage
    if any(
        "gpu" in str(device).lower() or "cuda" in str(device).lower()
        for device in jax.devices()
    ):
        logger.info("✅ JAX is using GPU/CUDA devices!")
        # Test GPU computation
        test_gpu_computation()
    else:
        logger.info("⚠️ JAX is using CPU only")


def test_gpu_computation():
    """Test GPU computation with a simple operation."""
    logger.info("🧪 Testing GPU computation...")

    try:
        # Create test arrays
        key = jax.random.PRNGKey(42)
        x = jax.random.normal(key, (1000, 1000))

        # Place on GPU if available
        if jax.devices("gpu"):
            x = jax.device_put(x, jax.devices("gpu")[0])
            logger.info(f"📍 Test array placed on: {x.device}")

        # Perform computation
        start_time = time.time()
        result = jnp.dot(x, x.T)
        result.block_until_ready()  # Wait for GPU computation to complete
        end_time = time.time()

        logger.info(
            f"🔥 GPU test computation completed in {end_time - start_time:.4f} seconds"
        )
        logger.info(f"📊 Result shape: {result.shape}, device: {result.device}")

    except Exception as e:
        logger.error(f"❌ GPU test failed: {e}")


if __name__ == "__main__":
    compare_implementations()
