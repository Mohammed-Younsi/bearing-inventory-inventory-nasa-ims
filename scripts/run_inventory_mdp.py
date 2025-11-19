# scripts/run_inventory_mdp.py

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.inventory.mdp_inventory import (
    InventoryMDPConfig,
    build_demand_pmf,
    value_iteration,
    simulate_inventory,
)


def main() -> None:
    # Rough demand calibration:
    # From Gamma model: mean TTF ~ 332 steps per bearing.
    # If we monitor, say, 50 bearings, expected failures per step ≈ 50 / 332 ≈ 0.15
    # We'll set demand_lambda ≈ 0.15–0.3 as a starting point.
    config = InventoryMDPConfig(
        max_inventory=15,
        max_order=10,
        holding_cost=1.0,
        fixed_order_cost=3.0,
        variable_order_cost=1.0,
        stockout_cost=30.0,
        discount=0.99,
        demand_lambda=0.2,
        demand_max=7,
    )

    demand_pmf = build_demand_pmf(config)

    print("Demand pmf (truncated):")
    for d in sorted(demand_pmf.keys()):
        print(f"  D={d}: {demand_pmf[d]:.4f}")
    print()

    # Solve MDP
    V, policy = value_iteration(config, demand_pmf)
    print("Optimal policy (state -> order quantity):")
    for s in range(config.max_inventory + 1):
        print(f"  Inventory={s:2d} -> Order {policy[s]} units")
    print()

    # Quick simulation under optimal policy
    rng = np.random.default_rng(123)
    initial_state = 5
    n_steps = 500

    states, costs = simulate_inventory(
        config=config,
        demand_pmf=demand_pmf,
        policy=policy,
        initial_state=initial_state,
        n_steps=n_steps,
        random_state=rng,
    )

    avg_cost = float(np.mean(costs))
    print(f"Simulated {n_steps} steps from initial inventory {initial_state}.")
    print(f"Average realized one-step cost ≈ {avg_cost:.2f}")


if __name__ == "__main__":
    main()

