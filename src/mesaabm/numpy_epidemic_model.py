"""
Numpy-based SIRS Epidemic Model for performance comparison.
"""

from dataclasses import dataclass
from typing import Tuple, Dict
import numpy as np
from .logging_config import get_logger

# Set up fancy logging
logger = get_logger(__name__)


@dataclass
class NumpyEpidemicParameters:
    """Parameters for the numpy-based SIRS epidemic model."""

    # Infection parameters
    base_infection_prob: float = 0.1  # Base probability of infection at distance 1
    max_infection_distance: float = 3.0  # Maximum distance for infection

    # Recovery parameters
    recovery_prob: float = 0.05  # Probability of recovering each step

    # Immunity loss parameters
    immunity_loss_prob: float = 0.01  # Probability of losing immunity (R -> S)

    # Initial conditions
    initial_infected_fraction: float = 0.05  # Fraction of agents initially infected


class NumpyEpidemicModel:
    """Numpy-based SIRS epidemic model for high performance."""

    def __init__(
        self,
        num_agents: int,
        grid_size: int,
        seed: int,
        epidemic_params: NumpyEpidemicParameters = None,
    ):
        self.num_agents = num_agents
        self.grid_size = grid_size
        self.epidemic_params = epidemic_params or NumpyEpidemicParameters()
        self.step_count = 0

        # Set random seed
        np.random.seed(seed)

        # Initialize agent arrays
        self.positions = np.random.randint(0, grid_size, size=(num_agents, 2))

        # Health states: 0=Susceptible, 1=Infected, 2=Recovered
        self.health_states = np.zeros(num_agents, dtype=np.int8)

        # Tracking arrays
        self.days_infected = np.zeros(num_agents, dtype=np.int16)
        self.days_recovered = np.zeros(num_agents, dtype=np.int16)

        # Initialize infected agents
        num_initially_infected = max(
            1, int(num_agents * epidemic_params.initial_infected_fraction)
        )
        infected_indices = np.random.choice(
            num_agents, size=num_initially_infected, replace=False
        )
        self.health_states[infected_indices] = 1  # Set to infected

        logger.info(
            f"🧮 Numpy SIRS Model initialized: {num_agents} agents on {grid_size}x{grid_size} grid"
        )
        logger.info(
            f"📊 Initial: {num_initially_infected} infected, {num_agents - num_initially_infected} susceptible"
        )

    def calculate_distances(self) -> np.ndarray:
        """Calculate pairwise distances between all agents with torus wrapping."""
        # Broadcast positions for vectorized distance calculation
        pos1 = self.positions[:, np.newaxis, :]  # Shape: (n_agents, 1, 2)
        pos2 = self.positions[np.newaxis, :, :]  # Shape: (1, n_agents, 2)

        # Calculate absolute differences
        diff = np.abs(pos1 - pos2)

        # Apply torus wrapping
        diff = np.minimum(diff, self.grid_size - diff)

        # Calculate Euclidean distances
        distances = np.linalg.norm(diff, axis=2)

        return distances

    def calculate_infection_probabilities(self, distances: np.ndarray) -> np.ndarray:
        """Calculate infection probabilities based on distances."""
        # Mask for distances within infection range
        valid_distances = distances <= self.epidemic_params.max_infection_distance

        # Avoid division by zero
        safe_distances = np.maximum(distances, 1.0)

        # Calculate probabilities (inversely proportional to distance)
        probabilities = self.epidemic_params.base_infection_prob / safe_distances
        probabilities = np.minimum(probabilities, 1.0)  # Cap at 100%

        # Zero out probabilities for distances beyond max range
        probabilities[~valid_distances] = 0.0

        return probabilities

    def move_agents(self):
        """Move all agents randomly."""
        # Random movement in Moore neighborhood
        dx = np.random.randint(-1, 2, size=self.num_agents)
        dy = np.random.randint(-1, 2, size=self.num_agents)

        # Update positions with torus wrapping
        self.positions[:, 0] = (self.positions[:, 0] + dx) % self.grid_size
        self.positions[:, 1] = (self.positions[:, 1] + dy) % self.grid_size

    def process_infections(self):
        """Process all potential infections using vectorized operations."""
        # Get infected and susceptible agent indices
        infected_mask = self.health_states == 1
        susceptible_mask = self.health_states == 0

        if not np.any(infected_mask) or not np.any(susceptible_mask):
            return  # No infections possible

        # Calculate distances between all agents
        distances = self.calculate_distances()

        # Calculate infection probabilities
        infection_probs = self.calculate_infection_probabilities(distances)

        # Create interaction matrix: infected -> susceptible only
        interaction_matrix = (
            infected_mask[:, np.newaxis] & susceptible_mask[np.newaxis, :]
        )

        # Apply infection probabilities only to valid interactions
        effective_probs = infection_probs * interaction_matrix

        # Generate random numbers for infection attempts
        random_values = np.random.random((self.num_agents, self.num_agents))

        # Determine successful infections
        infections = random_values < effective_probs

        # Get newly infected agents (any susceptible agent that got infected)
        newly_infected = susceptible_mask & np.any(infections, axis=0)

        # Update health states
        self.health_states[newly_infected] = 1  # Set to infected
        self.days_infected[newly_infected] = 0  # Reset infection counter

        # Log infections
        num_new_infections = np.sum(newly_infected)
        if num_new_infections > 0:
            logger.info(f"🦠 {num_new_infections} new infections occurred")

    def process_recoveries(self):
        """Process recoveries using vectorized operations."""
        infected_mask = self.health_states == 1

        if not np.any(infected_mask):
            return

        # Increment days infected
        self.days_infected[infected_mask] += 1

        # Generate random numbers for recovery attempts
        recovery_random = np.random.random(self.num_agents)

        # Determine recoveries
        recoveries = infected_mask & (
            recovery_random < self.epidemic_params.recovery_prob
        )

        # Update health states
        self.health_states[recoveries] = 2  # Set to recovered
        self.days_recovered[recoveries] = 0  # Reset recovery counter

        # Log recoveries
        num_recoveries = np.sum(recoveries)
        if num_recoveries > 0:
            logger.info(f"💚 {num_recoveries} agents recovered")

    def process_immunity_loss(self):
        """Process immunity loss using vectorized operations."""
        recovered_mask = self.health_states == 2

        if not np.any(recovered_mask):
            return

        # Increment days recovered
        self.days_recovered[recovered_mask] += 1

        # Generate random numbers for immunity loss attempts
        immunity_random = np.random.random(self.num_agents)

        # Determine immunity losses
        immunity_losses = recovered_mask & (
            immunity_random < self.epidemic_params.immunity_loss_prob
        )

        # Update health states
        self.health_states[immunity_losses] = 0  # Set to susceptible

        # Log immunity losses
        num_immunity_losses = np.sum(immunity_losses)
        if num_immunity_losses > 0:
            logger.info(f"🔄 {num_immunity_losses} agents lost immunity")

    def get_state_counts(self) -> Dict[str, int]:
        """Get counts of agents in each health state."""
        unique, counts = np.unique(self.health_states, return_counts=True)
        state_counts = {"S": 0, "I": 0, "R": 0}

        for state, count in zip(unique, counts):
            if state == 0:
                state_counts["S"] = count
            elif state == 1:
                state_counts["I"] = count
            elif state == 2:
                state_counts["R"] = count

        return state_counts

    def step(self):
        """Execute one simulation step."""
        self.step_count += 1

        logger.info(f"📈 === NUMPY STEP {self.step_count} START ===")

        # Get state counts before step
        state_counts = self.get_state_counts()
        logger.info(
            f"📊 Population: {state_counts['S']}S, "
            f"{state_counts['I']}I, "
            f"{state_counts['R']}R"
        )

        # Execute all model processes
        self.move_agents()
        self.process_infections()
        self.process_recoveries()
        self.process_immunity_loss()

        logger.info(f"📉 === NUMPY STEP {self.step_count} END ===")

    def run_simulation(self, num_steps: int) -> list:
        """Run the simulation for a specified number of steps."""
        logger.info(f"🏁 Starting numpy simulation for {num_steps} steps")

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

        logger.info("🎊 Numpy simulation completed!")

        final_counts = self.get_state_counts()
        logger.info(
            f"📈 Final state: {final_counts['S']} Susceptible, "
            f"{final_counts['I']} Infected, "
            f"{final_counts['R']} Recovered"
        )

        return history
