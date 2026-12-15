# Swarm Ambulance Route Optimization

An academic ambulance dispatch simulation. ACO is the primary route optimizer; discrete PSO, Dijkstra and A* provide comparisons. The project includes a shared road graph, simulated traffic, dispatch under constrained ambulance and hospital capacity, a Folium map, and an interactive Streamlit dashboard.

## What the interface does

- Click a point on the map to set an ambulance start, then switch the selector to set an emergency location. Both points snap to the nearest node in the loaded road graph.
- Compare ACO, PSO, Dijkstra and A* on the same traffic snapshot. The nearest reachable hospital is chosen automatically for the response.
- Choose the algorithms in the sidebar. Only the controls for selected stochastic algorithms appear: ACO ants/iterations/alpha/beta/evaporation/deposit, or PSO candidate routes/swarm/iterations/inertia/cognitive/social coefficients. The random seed and traffic controls are shared.
- Use the Algorithm lab as a verifier for all four algorithms: the inspection dropdown always lists ACO, PSO, Dijkstra and A*. If one was not included in the last comparison, the lab asks you to select it and rerun. For each algorithm: ACO shows evaluated ant paths, Ant 1's transition options and probabilities, and pheromone evaporation/deposits; PSO shows route candidates and particle/personal/global-best traces; Dijkstra and A* show expanded nodes and accepted/rejected edge relaxations. Each verifier includes a compact graph highlighting evaluated alternatives and the chosen path.
- Simulate traffic peak hours, delay a road and optionally close a road segment before rerouting.
- Set the number of available ambulances, simultaneous call demand and hospital capacities. The assignment panel shows served and waiting calls.

## Road data modes

On first run, the dashboard uses a clearly labeled synthetic 50-node grid so it works offline. This fixture is for algorithm development; its routes are not real streets. To use OpenStreetMap roads in the Islamabad–Rawalpindi study area, run:

```bash
python -m environment.graph_builder --output environment/data/roads.graphml.gz
```

This downloads the configured road area from OpenStreetMap. After the graph file exists, restart Streamlit; the app will use the OSM road graph and real street map as its route network. User-picked points must lie inside the loaded graph coverage and are snapped to its nearest road node. Facility points and hospital capacity remain simulated assumptions.

## Install and run

Python 3.10 or later:

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

On macOS/Linux, activate with `source .venv/bin/activate`.

## Tests

```bash
pytest tests/ -v
```

## Algorithms and measures

Every route uses edge travel time in seconds. Road length is in metres. ACO's transition probability uses pheromone intensity `τ`, estimated total travel time, alpha and beta; it first calculates shortest-time cost-to-go values and allows ants to choose only unvisited neighbors that make progress toward the target. Pheromone evaporates by rho and successful ants deposit in proportion to inverse route cost. This guidance keeps ant walks valid on the large road graph; it narrows exploration to goal-progressing options. The dynamic ACO module can preserve and partially reset pheromones after an environment update.

PSO selects among a bounded set of candidate simple routes. It is a discrete route-candidate search, not a globally exact optimizer. Dijkstra and A* use the same time weights. The fleet assignment uses the contributed capacity-aware batch dispatcher. Ambulance counts, hospital capacity, traffic and emergency demand in the dashboard are simulation inputs; no live fleet, patient, GPS, bed, or traffic feed is connected.

