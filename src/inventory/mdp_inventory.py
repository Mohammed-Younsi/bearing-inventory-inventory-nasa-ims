# src/inventory/mdp_inventory.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Callable

import math
import numpy as np


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

@dataclass
class InventoryMDPConfig:
    """
    Configuration for a simple periodic-review inventory MDP with instant delivery.

    State:
        i = on-hand inventory (0..max_inventory)

    Action:
        q = order quantity (0..max_order), arrives immediately.

    Demand:
        D is a non-negative integer random variable with pmf demand_pmf(d).

    Cost per period:
        cost = holding_cost * inventory_end
             + fixed_order_cost * [q > 0]
             + variable_order_cost * q
             + stockout_cost * max(D - inventory_start - q, 0)

    Discount factor gamma in (0, 1).
    """
    max_inventory: int = 20
    max_order: int = 10

    holding_cost: float = 1.0
    fixed_order_cost: float = 5.0
    variable_order_cost: float = 1.0
    stockout_cost: float = 20.0

    discount: float = 0.99

    # Demand parameters (Poisson for now)
    demand_lambda: float = 0.3  # expected demand per period

    # Truncation for Poisson tail (0..demand_max)
    demand_max: int = 10


# --------------------------------------------------------------------------- #
# Demand model
# --------------------------------------------------------------------------- #

def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * lam**k / math.factorial(k)


def build_demand_pmf(config: InventoryMDPConfig) -> Dict[int, float]:
    """
    Build a discrete pmf for D = 0..demand_max using Poisson(lambda).
    The tail beyond demand_max is lumped into demand_max.
    """
    lam = config.demand_lambda
    d_max = config.demand_max

    probs = {}
    total = 0.0
    for d in range(d_max):
        p = poisson_pmf(d, lam)
        probs[d] = p
        total += p

    tail = 1.0 - total
    probs[d_max] = probs.get(d_max, 0.0) + tail

    return probs


# --------------------------------------------------------------------------- #
# MDP components
# --------------------------------------------------------------------------- #

def enumerate_states(config: InventoryMDPConfig) -> List[int]:
    """State is just on-hand inventory i ∈ {0, ..., max_inventory}."""
    return list(range(config.max_inventory + 1))


def feasible_actions(config: InventoryMDPConfig, state: int) -> List[int]:
    """Action is order quantity q, truncated so inventory doesn't exceed max."""
    i = state
    max_q_given_capacity = config.max_inventory - i
    return list(range(min(config.max_order, max_q_given_capacity) + 1))


def transition_and_cost(
    config: InventoryMDPConfig,
    demand_pmf: Dict[int, float],
    state: int,
    action: int,
) -> Tuple[Dict[int, float], float]:
    """
    Given state i and action q, return:

        - P(next_state | i, q) as dict {j: prob}
        - Expected one-step cost C(i, q)

    We integrate over demand D.
    """
    i = state
    q = action
    max_inv = config.max_inventory

    # Initialize transition distribution and expected cost
    next_state_probs: Dict[int, float] = {}
    expected_cost = 0.0

    for d, p_d in demand_pmf.items():
        # Inventory after order, before demand
        inv_before_demand = i + q

        # Demand d is realized
        sales = min(inv_before_demand, d)
        stockout = max(d - inv_before_demand, 0)
        inv_end = inv_before_demand - sales

        # Clip to state space just in case
        inv_end = max(0, min(max_inv, inv_end))

        # One-step cost for this demand realization
        holding = config.holding_cost * inv_end
        order_cost = (
            (config.fixed_order_cost if q > 0 else 0.0)
            + config.variable_order_cost * q
        )
        stockout_cost = config.stockout_cost * stockout

        c_one = holding + order_cost + stockout_cost

        expected_cost += p_d * c_one
        next_state_probs[inv_end] = next_state_probs.get(inv_end, 0.0) + p_d

    return next_state_probs, expected_cost


# --------------------------------------------------------------------------- #
# Value iteration
# --------------------------------------------------------------------------- #

def value_iteration(
    config: InventoryMDPConfig,
    demand_pmf: Dict[int, float],
    tol: float = 1e-5,
    max_iter: int = 10_000,
) -> Tuple[dict, dict]:
    """
    Solve the inventory MDP by value iteration.

    Returns
    -------
    V : dict {state: value}
    policy : dict {state: optimal_action}
    """
    gamma = config.discount
    states = enumerate_states(config)

    # Initialize value function
    V = {s: 0.0 for s in states}
    policy = {s: 0 for s in states}

    for it in range(max_iter):
        delta = 0.0
        V_new = {}

        for s in states:
            best_value = float("inf")
            best_action = 0

            actions = feasible_actions(config, s)

            for a in actions:
                next_probs, cost = transition_and_cost(config, demand_pmf, s, a)
                expected_V_next = 0.0
                for s_next, p in next_probs.items():
                    expected_V_next += p * V[s_next]

                q_value = cost + gamma * expected_V_next

                if q_value < best_value:
                    best_value = q_value
                    best_action = a

            V_new[s] = best_value
            policy[s] = best_action
            delta = max(delta, abs(best_value - V[s]))

        V = V_new

        if delta < tol:
            # converged
            break

    return V, policy


# --------------------------------------------------------------------------- #
# Simple simulation under a given policy
# --------------------------------------------------------------------------- #

def simulate_inventory(
    config: InventoryMDPConfig,
    demand_pmf: Dict[int, float],
    policy: dict,
    initial_state: int,
    n_steps: int = 500,
    random_state: np.random.Generator | None = None,
) -> Tuple[List[int], List[float]]:
    """
    Simulate the inventory system under a given stationary policy.

    Returns
    -------
    states : list of visited states
    costs  : list of realized one-step costs
    """
    if random_state is None:
        random_state = np.random.default_rng()

    states = [initial_state]
    costs: List[float] = []

    # Precompute demand support & probabilities for sampling
    demand_values = np.array(list(demand_pmf.keys()), dtype=int)
    demand_probs = np.array([demand_pmf[d] for d in demand_values], dtype=float)

    state = initial_state

    for _ in range(n_steps):
        # Policy: choose action based on current state
        action = policy.get(state, 0)

        # Sample demand D
        D = int(random_state.choice(demand_values, p=demand_probs))

        # Apply same logic as in transition_and_cost but for one sample
        inv_before_demand = state + action
        sales = min(inv_before_demand, D)
        stockout = max(D - inv_before_demand, 0)
        inv_end = inv_before_demand - sales
        inv_end = max(0, min(config.max_inventory, inv_end))

        holding = config.holding_cost * inv_end
        order_cost = (
            (config.fixed_order_cost if action > 0 else 0.0)
            + config.variable_order_cost * action
        )
        stockout_cost = config.stockout_cost * stockout
        c_one = holding + order_cost + stockout_cost

        costs.append(c_one)
        states.append(inv_end)
        state = inv_end

    return states, costs

