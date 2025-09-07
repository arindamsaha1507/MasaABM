"""
JAX-based SIRS Epidemic Model for high-performance computation with JIT compilation and GPU support.
"""

from dataclasses import dataclass
from typing import Tuple, Dict
import numpy as np
import jax
import jax.numpy as jnp
from jax import random, jit, vmap, device_put
from functools import partial
from .logging_config import get_logger

# Configure JAX for GPU usage
import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".8"

# Set up fancy logging
logger = get_logger(__name__)

# Log available devices
devices = jax.devices()
logger.info(f"🔧 JAX available devices: {devices}")
if any(
    "gpu" in str(device).lower() or "cuda" in str(device).lower() for device in devices
):
    logger.info("🚀 GPU/CUDA devices detected!")
else:
    logger.info("💻 Using CPU devices")

# Set default device to GPU if available
try:
    gpu_device = jax.devices("gpu")[0]
    logger.info(f"🎯 Using GPU device: {gpu_device}")
except:
    logger.info("⚠️ No GPU available, using CPU")


@dataclass
class JaxEpidemicParameters:
    """Parameters for the JAX-based SIRS epidemic model."""

    # Infection parameters
    base_infection_prob: float = 0.1  # Base probability of infection at distance 1
    max_infection_distance: float = 3.0  # Maximum distance for infection

    # Recovery parameters
    recovery_prob: float = 0.05  # Probability of recovering each step

    # Immunity loss parameters
    immunity_loss_prob: float = 0.01  # Probability of losing immunity (R -> S)

    # Initial conditions
    initial_infected_fraction: float = 0.05  # Fraction of agents initially infected


class JaxEpidemicModel:
    """JAX-based SIRS epidemic model with JIT compilation for maximum performance."""

    def __init__(
        self,
        num_agents: int,
        grid_size: int,
        seed: int,
        epidemic_params: JaxEpidemicParameters = None,
    ):
        self.num_agents = num_agents
        self.grid_size = grid_size
        self.epidemic_params = epidemic_params or JaxEpidemicParameters()
        self.step_count = 0

        # Get the preferred device (GPU if available)
        try:
            self.device = jax.devices("gpu")[0]
            logger.info(f"🎯 Model will use GPU device: {self.device}")
        except:
            self.device = jax.devices("cpu")[0]
            logger.info(f"💻 Model will use CPU device: {self.device}")

        # Initialize JAX random key
        self.key = random.PRNGKey(seed)

        # Initialize agent arrays using JAX arrays and place on GPU
        self.key, pos_key = random.split(self.key)
        positions_cpu = random.randint(pos_key, (num_agents, 2), 0, grid_size)
        self.positions = device_put(positions_cpu, self.device)

        # Health states: 0=Susceptible, 1=Infected, 2=Recovered
        health_states_cpu = jnp.zeros(num_agents, dtype=jnp.int8)
        self.health_states = device_put(health_states_cpu, self.device)

        # Tracking arrays
        days_infected_cpu = jnp.zeros(num_agents, dtype=jnp.int16)
        days_recovered_cpu = jnp.zeros(num_agents, dtype=jnp.int16)
        self.days_infected = device_put(days_infected_cpu, self.device)
        self.days_recovered = device_put(days_recovered_cpu, self.device)

        # Initialize infected agents
        num_initially_infected = max(
            1, int(num_agents * epidemic_params.initial_infected_fraction)
        )

        self.key, infect_key = random.split(self.key)
        infected_indices = random.choice(
            infect_key, num_agents, shape=(num_initially_infected,), replace=False
        )
        self.health_states = self.health_states.at[infected_indices].set(1)

        logger.info(
            f"⚡ JAX SIRS Model initialized: {num_agents} agents on {grid_size}x{grid_size} grid"
        )
        logger.info(
            f"📊 Initial: {num_initially_infected} infected, {num_agents - num_initially_infected} susceptible"
        )

        # Compile JIT functions
        logger.info("🔧 Compiling JAX functions...")
        self._compile_functions()
        logger.info("✅ JAX functions compiled!")

    def _compile_functions(self):
        """Pre-compile JAX functions for optimal performance."""

        @jit
        def calculate_distances_jit(positions, grid_size):
            """JIT-compiled distance calculation with torus wrapping."""
            # Broadcast positions for vectorized distance calculation
            pos1 = positions[:, None, :]  # Shape: (n_agents, 1, 2)
            pos2 = positions[None, :, :]  # Shape: (1, n_agents, 2)

            # Calculate absolute differences
            diff = jnp.abs(pos1 - pos2)

            # Apply torus wrapping
            diff = jnp.minimum(diff, grid_size - diff)

            # Calculate Euclidean distances
            distances = jnp.linalg.norm(diff, axis=2)

            return distances

        @jit
        def calculate_infection_probabilities_jit(distances, base_prob, max_distance):
            """JIT-compiled infection probability calculation."""
            # Mask for distances within infection range
            valid_distances = distances <= max_distance

            # Avoid division by zero
            safe_distances = jnp.maximum(distances, 1.0)

            # Calculate probabilities (inversely proportional to distance)
            probabilities = base_prob / safe_distances
            probabilities = jnp.minimum(probabilities, 1.0)  # Cap at 100%

            # Zero out probabilities for distances beyond max range
            probabilities = jnp.where(valid_distances, probabilities, 0.0)

            return probabilities

        @jit
        def move_agents_jit(key, positions, grid_size):
            """JIT-compiled agent movement."""
            move_key1, move_key2 = random.split(key)

            # Random movement in Moore neighborhood
            dx = random.randint(move_key1, (positions.shape[0],), -1, 2)
            dy = random.randint(move_key2, (positions.shape[0],), -1, 2)

            # Update positions with torus wrapping
            new_positions = jnp.stack(
                [
                    (positions[:, 0] + dx) % grid_size,
                    (positions[:, 1] + dy) % grid_size,
                ],
                axis=1,
            )

            return new_positions

        @jit
        def process_infections_jit(
            key,
            positions,
            health_states,
            days_infected,
            grid_size,
            base_prob,
            max_distance,
        ):
            """JIT-compiled infection processing."""
            # Get masks for different health states
            infected_mask = health_states == 1
            susceptible_mask = health_states == 0

            # Calculate distances and infection probabilities
            distances = calculate_distances_jit(positions, grid_size)
            infection_probs = calculate_infection_probabilities_jit(
                distances, base_prob, max_distance
            )

            # Create interaction matrix: infected -> susceptible only
            interaction_matrix = infected_mask[:, None] & susceptible_mask[None, :]

            # Apply infection probabilities only to valid interactions
            effective_probs = infection_probs * interaction_matrix

            # Generate random numbers for infection attempts
            random_values = random.uniform(
                key, (positions.shape[0], positions.shape[0])
            )

            # Determine successful infections
            infections = random_values < effective_probs

            # Get newly infected agents (any susceptible agent that got infected)
            newly_infected = susceptible_mask & jnp.any(infections, axis=0)

            # Update health states and days infected
            new_health_states = jnp.where(newly_infected, 1, health_states)
            new_days_infected = jnp.where(newly_infected, 0, days_infected)

            return new_health_states, new_days_infected, jnp.sum(newly_infected)

        @jit
        def process_recoveries_jit(
            key, health_states, days_infected, days_recovered, recovery_prob
        ):
            """JIT-compiled recovery processing."""
            infected_mask = health_states == 1

            # Increment days infected
            new_days_infected = jnp.where(
                infected_mask, days_infected + 1, days_infected
            )

            # Generate random numbers for recovery attempts
            recovery_random = random.uniform(key, (health_states.shape[0],))

            # Determine recoveries
            recoveries = infected_mask & (recovery_random < recovery_prob)

            # Update health states and days recovered
            new_health_states = jnp.where(recoveries, 2, health_states)
            new_days_recovered = jnp.where(recoveries, 0, days_recovered)

            return (
                new_health_states,
                new_days_infected,
                new_days_recovered,
                jnp.sum(recoveries),
            )

        @jit
        def process_immunity_loss_jit(
            key, health_states, days_recovered, immunity_loss_prob
        ):
            """JIT-compiled immunity loss processing."""
            recovered_mask = health_states == 2

            # Increment days recovered
            new_days_recovered = jnp.where(
                recovered_mask, days_recovered + 1, days_recovered
            )

            # Generate random numbers for immunity loss attempts
            immunity_random = random.uniform(key, (health_states.shape[0],))

            # Determine immunity losses
            immunity_losses = recovered_mask & (immunity_random < immunity_loss_prob)

            # Update health states
            new_health_states = jnp.where(immunity_losses, 0, health_states)

            return new_health_states, new_days_recovered, jnp.sum(immunity_losses)

        # Store compiled functions
        self.calculate_distances_jit = calculate_distances_jit
        self.calculate_infection_probabilities_jit = (
            calculate_infection_probabilities_jit
        )
        self.move_agents_jit = move_agents_jit
        self.process_infections_jit = process_infections_jit
        self.process_recoveries_jit = process_recoveries_jit
        self.process_immunity_loss_jit = process_immunity_loss_jit

    def get_state_counts(self) -> Dict[str, int]:
        """Get counts of agents in each health state."""
        # Convert JAX array to numpy for counting
        health_states_np = np.array(self.health_states)
        unique, counts = np.unique(health_states_np, return_counts=True)

        state_counts = {"S": 0, "I": 0, "R": 0}

        for state, count in zip(unique, counts):
            if state == 0:
                state_counts["S"] = int(count)
            elif state == 1:
                state_counts["I"] = int(count)
            elif state == 2:
                state_counts["R"] = int(count)

        return state_counts

    def step(self):
        """Execute one simulation step using JIT-compiled functions."""
        self.step_count += 1

        logger.info(f"📈 === JAX STEP {self.step_count} START ===")

        # Get state counts before step
        state_counts = self.get_state_counts()
        logger.info(
            f"📊 Population: {state_counts['S']}S, "
            f"{state_counts['I']}I, "
            f"{state_counts['R']}R"
        )

        # Split random key for this step
        self.key, move_key, infect_key, recover_key, immunity_key = random.split(
            self.key, 5
        )

        # Move agents
        self.positions = self.move_agents_jit(move_key, self.positions, self.grid_size)

        # Process infections
        (
            self.health_states,
            self.days_infected,
            num_new_infections,
        ) = self.process_infections_jit(
            infect_key,
            self.positions,
            self.health_states,
            self.days_infected,
            self.grid_size,
            self.epidemic_params.base_infection_prob,
            self.epidemic_params.max_infection_distance,
        )

        # Log infections
        if num_new_infections > 0:
            logger.info(f"🦠 {num_new_infections} new infections occurred")

        # Process recoveries
        (
            self.health_states,
            self.days_infected,
            self.days_recovered,
            num_recoveries,
        ) = self.process_recoveries_jit(
            recover_key,
            self.health_states,
            self.days_infected,
            self.days_recovered,
            self.epidemic_params.recovery_prob,
        )

        # Log recoveries
        if num_recoveries > 0:
            logger.info(f"💚 {num_recoveries} agents recovered")

        # Process immunity loss
        (
            self.health_states,
            self.days_recovered,
            num_immunity_losses,
        ) = self.process_immunity_loss_jit(
            immunity_key,
            self.health_states,
            self.days_recovered,
            self.epidemic_params.immunity_loss_prob,
        )

        # Log immunity losses
        if num_immunity_losses > 0:
            logger.info(f"🔄 {num_immunity_losses} agents lost immunity")

        logger.info(f"📉 === JAX STEP {self.step_count} END ===")

    def run_simulation(self, num_steps: int) -> list:
        """Run the simulation for a specified number of steps."""
        logger.info(f"🏁 Starting JAX simulation for {num_steps} steps")

        history = []

        for step in range(num_steps):
            self.step()

            # Record state counts
            state_counts = self.get_state_counts()
            history.append(state_counts.copy())

            # Check if epidemic has ended
            if state_counts["I"] == 0:
                logger.info("🎊 Epidemic ended - no infected agents remaining!")
                break

        logger.info("🎊 JAX simulation completed!")

        final_counts = self.get_state_counts()
        logger.info(
            f"📈 Final state: {final_counts['S']} Susceptible, "
            f"{final_counts['I']} Infected, "
            f"{final_counts['R']} Recovered"
        )

        return history
