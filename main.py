from dataclasses import dataclass
from enum import Enum
from typing import Optional
import math

import mesa
import numpy as np

from mesa.discrete_space import CellAgent, OrthogonalMooreGrid
from logging_config import get_logger

# Set up fancy logging
logger = get_logger(__name__)


class HealthState(Enum):
    """Enumeration of possible health states in SIRS model."""

    SUSCEPTIBLE = "S"
    INFECTED = "I"
    RECOVERED = "R"


@dataclass
class EpidemicParameters:
    """Parameters for the SIRS epidemic model."""

    # Infection parameters
    base_infection_prob: float = 0.1  # Base probability of infection at distance 1
    max_infection_distance: float = 3.0  # Maximum distance for infection

    # Recovery parameters
    recovery_prob: float = 0.05  # Probability of recovering each step

    # Immunity loss parameters
    immunity_loss_prob: float = 0.01  # Probability of losing immunity (R -> S)

    # Initial conditions
    initial_infected_fraction: float = 0.05  # Fraction of agents initially infected


@dataclass
class AgentProperties:
    """Properties of an agent in the SIRS epidemic model."""

    health_state: HealthState
    days_infected: int = 0  # Days since infection (for recovery tracking)
    days_recovered: int = 0  # Days since recovery (for immunity loss tracking)


class EpidemicAgent(CellAgent):
    """Agent in the SIRS epidemic model."""

    def __init__(self, model, cell, properties: AgentProperties):
        super().__init__(model)
        self.cell = cell
        self.properties = properties

    def move(self):
        """Move the agent to a new cell."""
        new_cell = self.cell.neighborhood.select_random_cell()
        self.cell.remove_agent(self)
        new_cell.add_agent(self)
        self.cell = new_cell

    def calculate_infection_probability(self, distance: float) -> float:
        """Calculate infection probability based on distance."""
        if distance > self.model.epidemic_params.max_infection_distance:
            return 0.0

        # Infection probability inversely proportional to distance
        # Using 1/distance but capped and normalized
        if distance < 1.0:
            distance = 1.0  # Minimum distance to avoid division by zero

        prob = self.model.epidemic_params.base_infection_prob / distance
        return min(prob, 1.0)  # Cap at 100%

    def attempt_infection(self):
        """Attempt to infect nearby agents if this agent is infected."""
        if self.properties.health_state != HealthState.INFECTED:
            return

        # Get all agents in the neighborhood (within max infection distance)
        neighborhood_agents: list[EpidemicAgent] = list(self.cell.neighborhood.agents)

        for other_agent in neighborhood_agents:
            if (
                other_agent != self
                and other_agent.properties.health_state == HealthState.SUSCEPTIBLE
            ):

                # Calculate distance between agents
                pos1 = np.array(self.cell.coordinate)
                pos2 = np.array(other_agent.cell.coordinate)

                # Handle torus wrapping for distance calculation
                grid_size = self.model.grid.dimensions
                diff = np.abs(pos1 - pos2)
                diff = np.minimum(diff, np.array(grid_size) - diff)
                distance = np.linalg.norm(diff)

                # Calculate infection probability
                infection_prob = self.calculate_infection_probability(distance)

                if infection_prob > 0 and self.model.random.random() < infection_prob:
                    # Infection occurs!
                    other_agent.properties.health_state = HealthState.INFECTED
                    other_agent.properties.days_infected = 0

                    logger.info(
                        f"🦠 Agent #{self.unique_id} (at {self.cell.coordinate}) "
                        f"infected Agent #{other_agent.unique_id} (at {other_agent.cell.coordinate}) "
                        f"- Distance: {distance:.2f}, Prob: {infection_prob:.3f}"
                    )

    def update_health_state(self):
        """Update the agent's health state based on SIRS dynamics."""
        if self.properties.health_state == HealthState.INFECTED:
            self.properties.days_infected += 1

            # Check for recovery
            if self.model.random.random() < self.model.epidemic_params.recovery_prob:
                self.properties.health_state = HealthState.RECOVERED
                self.properties.days_recovered = 0

                logger.info(
                    f"💚 Agent #{self.unique_id} (at {self.cell.coordinate}) "
                    f"recovered after {self.properties.days_infected} days"
                )

        elif self.properties.health_state == HealthState.RECOVERED:
            self.properties.days_recovered += 1

            # Check for immunity loss
            if (
                self.model.random.random()
                < self.model.epidemic_params.immunity_loss_prob
            ):
                self.properties.health_state = HealthState.SUSCEPTIBLE

                logger.info(
                    f"🔄 Agent #{self.unique_id} (at {self.cell.coordinate}) "
                    f"lost immunity after {self.properties.days_recovered} days"
                )

    def step(self):
        """Execute one step of the agent."""
        self.move()
        self.attempt_infection()
        self.update_health_state()


class EpidemicModel(mesa.Model):
    """SIRS epidemic model."""

    def __init__(
        self,
        num_agents: int,
        size: int,
        seed: int,
        epidemic_params: Optional[EpidemicParameters] = None,
    ):
        super().__init__(seed=seed)
        self.num_agents = num_agents
        self.grid = OrthogonalMooreGrid((size, size), torus=True, random=self.random)
        self.epidemic_params = epidemic_params or EpidemicParameters()

        self.agent_list: list[EpidemicAgent] = []

        logger.info(f"🦠 Initializing SIRS Epidemic Model ({size}x{size} grid)")

        # Calculate number of initially infected agents
        num_initially_infected = max(
            1, int(self.num_agents * self.epidemic_params.initial_infected_fraction)
        )

        for i in range(self.num_agents):
            # Choose a random cell
            cell = self.random.choice(self.grid.all_cells.cells)

            # Determine initial health state
            if i < num_initially_infected:
                initial_state = HealthState.INFECTED
                state_emoji = "🦠"
                state_name = "INFECTED"
            else:
                initial_state = HealthState.SUSCEPTIBLE
                state_emoji = "😷"
                state_name = "SUSCEPTIBLE"

            agent = EpidemicAgent(
                self, cell, AgentProperties(health_state=initial_state)
            )

            # Add agent to the cell
            cell.add_agent(agent)
            self.agent_list.append(agent)

            logger.info(
                f"⭐ Agent #{agent.unique_id} spawned at {cell.coordinate} - {state_emoji} {state_name}"
            )

        logger.info(
            f"🎮 Epidemic model ready! {self.num_agents} agents ({num_initially_infected} initially infected)"
        )

    def get_state_counts(self) -> dict:
        """Get counts of agents in each health state."""
        counts = {state: 0 for state in HealthState}

        for agent in self.agent_list:
            counts[agent.properties.health_state] += 1

        return counts

    def step(self):
        """Advance the model by one step."""
        step_num = getattr(self, "_step_count", 0) + 1
        setattr(self, "_step_count", step_num)

        logger.info(f"📈 === STEP {step_num} START ===")

        # Get state counts before step
        state_counts = self.get_state_counts()
        logger.info(
            f"📊 Population: {state_counts[HealthState.SUSCEPTIBLE]}S, "
            f"{state_counts[HealthState.INFECTED]}I, "
            f"{state_counts[HealthState.RECOVERED]}R"
        )

        # Shuffle agents and execute their step method
        self.random.shuffle(self.agent_list)
        for agent in self.agent_list:
            agent.step()

        logger.info(f"📉 === STEP {step_num} END ===")


# Create epidemic parameters
epidemic_params = EpidemicParameters(
    base_infection_prob=0.15,
    max_infection_distance=2.5,
    recovery_prob=0.08,
    immunity_loss_prob=0.02,
    initial_infected_fraction=0.1,
)

logger.info("🎯 Starting SIRS Epidemic Simulation!")
model = EpidemicModel(num_agents=100, size=10, seed=42, epidemic_params=epidemic_params)

logger.info("🏁 Beginning simulation steps...")
for step_num in range(1, 51):  # Run for 50 steps
    logger.info(f"🔄 Step {step_num}/50")
    model.step()

    # Check if epidemic has ended
    state_counts = model.get_state_counts()
    if state_counts[HealthState.INFECTED] == 0:
        logger.info("🎊 Epidemic has ended - no infected agents remaining!")
        break

logger.info("🎊 Simulation completed!")

# Final statistics
final_counts = model.get_state_counts()
logger.info(
    f"📈 Final state: {final_counts[HealthState.SUSCEPTIBLE]} Susceptible, "
    f"{final_counts[HealthState.INFECTED]} Infected, "
    f"{final_counts[HealthState.RECOVERED]} Recovered"
)
