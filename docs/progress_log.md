# Integration and verification record

## Inspected contributions

The supplied archive `Swarm_project_final_repo-main.zip` contains Hassan's `ambulance_aco_hassan` source, Wisam's `Wisam Project swarm` source, a Haseeb backend handoff ZIP, and a nested `swarm project.zip` containing evaluation, plotting, map, and Streamlit files. The one-byte `Wisam Swarm` entry is not a usable folder. No separate fifth contribution folder was present. An additional `swarm-pathplanning-71.zip` exists in Downloads, but the archive supplied in the request already includes the Haseeb handoff; the separate archive was not substituted for it.

## Integration decisions

- Kept Wisam's OSMnx graph builder, location snapping, traffic snapshots, scenario generation and synthetic fixture.
- Kept Hassan's ACO, dynamic ACO, elitist ACO and tuning artifacts in their original inspected copy; integrated the algorithm modules and changed edge-cost interpretation to prefer `travel_time_s` / `travel_time` and to convert kph to m/s when deriving seconds.
- Kept Haseeb's Dijkstra/A*, discrete candidate-route PSO, capacity-aware dispatch and hybrid implementation in the inspected source. Integrated the routing and dispatch modules; changed imports for package layout.
- Kept the contributed metrics, comparison runner, plots and Folium map. Replaced the export-only viewer with an interactive dispatch dashboard. It loads the cached Islamabad?Rawalpindi OpenStreetMap road graph when available, and falls back to a labeled synthetic fixture.
- Did not copy prebuilt virtual environments or any generated dependency artifacts into the deliverable.

## Delivered interface and verification status

- Map dispatch: users select arbitrary map points for ambulance origin and emergency, which snap to nearby road nodes. The nearest reachable listed hospital is selected for transport.
- Algorithm-specific controls: the sidebar shows ACO controls only when ACO is selected and PSO controls only when PSO is selected. Common seed and simulated traffic controls remain shared.
- Algorithm verifier: route candidates, objective/rule and compact explored-versus-selected graph are available for all four algorithms. ACO includes valid ants by iteration, Ant 1 transition probabilities, pheromone evaporation/deposits and convergence. PSO includes candidate routes and particle/personal/global-best traces. Dijkstra/A* include expanded nodes and accepted/rejected edge relaxations.
- Fleet scenario: ambulance availability, call count and hospital capacity can be changed; a limited fleet reports served and waiting calls. The scenario seed uses the same shared random-seed control as the routing algorithms.
- Verifier dropdown: always lists ACO, PSO, Dijkstra and A*. Choosing an algorithm omitted from the last comparison gives a clear prompt to include it and rerun.
- Traffic scenario: simulated time and delays can be changed and a selected road segment can be closed for rerouting. These values are scenarios, not live operational feeds.
- Real-road graph: cached OSMnx GraphML is present at `environment/data/roads.graphml.gz` (15,327 nodes; 38,128 directed edges). The configured study area is Islamabad?Rawalpindi.

## Test report

- `python -m compileall -q .`: passed.
- `pytest tests -q`: 6 passed after the fleet seed and verifier dropdown fixes.
- Streamlit AppTest checks: initial, route-comparison and constrained-fleet flows completed without app exceptions; the fleet scenario served three calls and left one waiting when only three ambulances were available for four calls.
- Live browser check: map loaded the OSM graph; PSO-only controls omitted ACO parameters; the verifier dropdown listed all four algorithms and displayed Dijkstra expanded-node/link-decision details; the fleet scenario served three calls with one waiting when three units were available for four calls.
- OSM route smoke check: ACO, PSO, Dijkstra and A* returned routes on the cached graph; Dijkstra and A* agreed on the time-optimal result in the checked scenario.

## Known scope limits

- Road locations and route geometry use OpenStreetMap for the configured region. Facility positions, emergency demand, fleet size, hospital capacities, traffic and road incidents are simulated inputs.
- ACO uses a shortest-time cost-to-go corridor to prevent invalid wandering on the large road graph; transition probabilities and pheromones still select among valid progress-making next hops.
- PSO searches a bounded set of candidate simple routes, not every possible route. It is a heuristic comparison, while Dijkstra provides the exact shortest path for the current nonnegative edge-time snapshot.
- Timing comparisons depend on this machine and current parameter settings; they are demonstration results, not operational response-time guarantees.
