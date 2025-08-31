import logging

from dataclasses import dataclass

import mesa
import numpy as np
import seaborn as sns


from mesa.discrete_space import CellAgent, OrthogonalMooreGrid, grid
from mesa.experimental.devs import ABMSimulator


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Strategy:
    """Class to hold strategy information."""

    rock: float
    paper: float
    scissors: float

    @property
    def total(self):
        return self.rock + self.paper + self.scissors

    def normalize(self):
        total = self.total

        if total > 0:
            self.rock /= total
            self.paper /= total
            self.scissors /= total

        else:
            self.rock = 0.0
            self.paper = 0.0
            self.scissors = 0.0

    def __setattr__(self, name, value):

        if name in ["rock", "paper", "scissors"]:

            if value < 0:
                logger.warning("Strategy values must be between 0 and 1. Setting to 0.")
            elif value > 1:
                logger.warning("Strategy values must be between 0 and 1. Setting to 1.")

            value = min(max(value, 0.0), 1.0)

        super().__setattr__(name, value)


@dataclass(frozen=True)
class RewardMatrix:
    """Class to hold the reward matrix for the game."""

    matrix: np.ndarray

    def __post_init__(self):
        self.check_matrix(self.matrix)

    def check_matrix(self, matrix: np.ndarray):

        if matrix.shape != (3, 3):
            raise ValueError("Reward matrix must be 3x3.")

        if not np.diag(matrix).all() == 0:
            raise ValueError("Reward matrix must have zero diagonal.")

        negatives = [(0, 1), (1, 2), (2, 0)]
        for i, j in negatives:
            if matrix[i, j] >= 0:
                raise ValueError("Reward matrix must be strictly dominated.")

        positives = [(0, 2), (1, 0), (2, 1)]
        for i, j in positives:
            if matrix[i, j] <= 0:
                raise ValueError("Reward matrix must be strictly dominated.")

    def reward(self, action: int, opponent_action: int) -> float:
        return self.matrix[action, opponent_action]


@dataclass
class AgentProperties:
    """Class to hold properties of an agent."""

    energy: int
    strategy: Strategy


class Agent(CellAgent):
    """Class to represent an agent in the model."""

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

    def interact(self):
        """Interact with other agents in the cell."""

        # Check if there are other agents in the neighborhood
        neighborhood_agents = list(self.cell.neighborhood.agents)

        if len(neighborhood_agents) > 1:  # More than just this agent
            # Remove self from the list to interact with others
            other_agents = [agent for agent in neighborhood_agents if agent != self]
            if other_agents:
                other_agent = self.model.random.choice(other_agents)
                logger.info(
                    f"Agent {self.unique_id} is interacting with {other_agent.unique_id}."
                )

    def step(self):
        """Execute one step of the agent."""
        self.move()
        self.interact()


class Game(mesa.Model):
    """Class to represent the game model."""

    def __init__(self, num_agents: int, size: int, seed: int):

        super().__init__(seed=seed)
        self.num_agents = num_agents
        self.grid = OrthogonalMooreGrid((size, size), torus=True, random=self.random)

        self.agent_list = []

        for _ in range(self.num_agents):
            # Choose a random cell
            cell = self.random.choice(self.grid.all_cells.cells)
            agent = Agent(
                self,
                cell,
                AgentProperties(
                    energy=100, strategy=Strategy(rock=1.0, paper=0.0, scissors=0.0)
                ),
            )
            # Add agent to the cell
            cell.add_agent(agent)
            self.agent_list.append(agent)

    def step(self):
        """Advance the model by one step."""
        # Shuffle agents and execute their step method
        self.random.shuffle(self.agent_list)
        for agent in self.agent_list:
            agent.step()


model = Game(num_agents=2, size=10, seed=42)

for _ in range(20):
    model.step()
