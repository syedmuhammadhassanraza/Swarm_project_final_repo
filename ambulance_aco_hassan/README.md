# Ambulance Route Optimization — ACO Module
**Owner:** Hassan (Member 2)  
**Branch:** `feat/aco`  
**Project:** Real-Time Ambulance Route Optimization Using Swarm Intelligence

This module implements Ant Colony Optimization (ACO) for finding a low-cost route on a weighted road graph. It is designed to work first with a synthetic 50-node graph and later with the shared Islamabad/Rawalpindi environment.

## Features
- Basic ant path construction with a probabilistic transition rule
- Pheromone evaporation and reinforcement
- Dynamic edge costs using distance, speed and traffic multiplier
- Dynamic rerouting support with partial pheromone reset
- Elitist ACO variant
- Convergence history and CSV parameter tuning
- Tests and a reproducible synthetic demo

## 1. Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Run the synthetic demo
```bash
python examples/run_demo.py
```

The demo builds a connected 50-node graph, runs ACO, and prints the selected route and total cost.

## 3. Run tests
```bash
pytest -q
```

## 4. Integration contract
The ACO solver accepts a NetworkX graph. Each edge should contain:
- `distance`: edge length in metres (or another consistent distance unit)
- `speed`: estimated speed in km/h (optional; defaults to 30)
- `traffic`: congestion multiplier (optional; defaults to 1.0)
- `blocked`: boolean (optional; blocked edges are excluded)

The environment team plans to expose `get_graph()` and `update_traffic(t)`. Once their module is ready, adapt the graph acquisition in the experiment runner; do not duplicate their environment implementation here.

## 5. Cost model
For an edge:
`travel_time = distance / (speed * traffic)` after converting units consistently.
The implementation uses a simple relative cost:
`distance / max(speed, minimum_speed) * traffic`.
This is sufficient for algorithm comparisons when all algorithms use the same edge-cost convention. For final experiments, agree on one unit convention with the environment and baseline members.

## 6. Weekly GitHub delivery plan
Use the weekly stages below as genuine milestones. Keep each commit focused and run tests before pushing.

| Week | Suggested commit | Files |
|---|---|---|
| 1 | `feat(aco): add ant path construction and synthetic graph demo` | `aco.py`, `graph_utils.py`, `examples/`, initial tests |
| 2 | `feat(aco): add pheromone evaporation and reinforcement` | pheromone update implementation, tests, docs |
| 3 | `feat(aco): add traffic-aware dynamic rerouting` | `aco_dynamic.py`, dynamic tests |
| 4 | `feat(aco): add distance speed traffic heuristic` | cost model and tests |
| 5 | `feat(aco): add parameter tuning and convergence export` | `tuning.py`, CSV output |
| 6 | `feat(aco): add elitist variant and experiment notes` | `aco_variants.py`, `results/`, report notes |

Do not commit files that are not implemented or tested yet. The starter package includes the complete working implementation so you can review and release it in these logical stages.

## 7. Suggested branch workflow
```bash
git switch -c feat/aco
git status
git add aco.py graph_utils.py examples tests
git commit -m "feat(aco): add ant path construction and synthetic graph demo"
git push -u origin feat/aco
```
For later weeks, stage only the files belonging to that milestone:
```bash
git add aco_dynamic.py tests
git commit -m "feat(aco): add traffic-aware dynamic rerouting"
git push
```

## 8. Limitations / next integration steps
- This is an algorithm module, not a live ambulance dispatch service.
- Traffic is simulated through edge attributes; real-time traffic feeds are not connected.
- The ACO solver finds a route between graph node IDs. The environment team supplies real road-network nodes and incident/hospital selection.
- Compare ACO against Dijkstra and A* using the same graph, edge costs, scenarios and repeated random seeds.
