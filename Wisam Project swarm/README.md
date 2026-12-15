# Group F ambulance routing environment

Wisam Saddique’s Environment and Data component for the Islamabad–Rawalpindi routing project. Install Python 3.11 or later and run the following commands from this directory. The saved road graph loads offline.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-env.txt
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python integration.py
.\.venv\Scripts\python integration.py --demo --seed 96 --minute 480
```

## Shared interface

```python
from environment import get_graph, get_scenario, update_traffic

base = get_graph()
case = get_scenario(seed=96)
before = update_traffic(479, case.events)
after = update_traffic(480, case.events)
```

- `get_graph()` returns a fresh directed NetworkX MultiDiGraph for the saved OSM study area. A road is a directed `(u, v, key)` triple. Node `x` is longitude and `y` is latitude. Each road supplies `length` (m), `speed_kph`, `base_time_s` and `travel_time_s`.
- `update_traffic(t, events=())` returns a new snapshot for absolute **minutes since local midnight on day 1**. Clock-time congestion repeats daily, with peaks 07:00–09:00 and 16:00–19:00, start inclusive and end exclusive. Arterials take 1.6× base time at peak, other roads 1.25×. An accident multiplies this time. Simultaneous accidents use the largest factor. A closure removes exactly one directed edge key for its interval. Calls compute from base costs, including when replayed out of order. Use the returned graph for both legs of a comparison.
- `get_scenario(seed=96)` returns the incident node, available simulated ambulances (station ID and road node), eligible hospitals with simulated free places, and timed road events. Scenarios are repeatable for the same graph, catalogue, seed and Python version. Baseline reachability is guaranteed at generation. A later closure can disconnect a destination. The example incident events run from minute 480 through 539. Pass `case.events` explicitly to activate them.
- Use `Environment.demo()` for the fixed 50-node synthetic graph, or `Environment.from_map(path)` for a different saved study-area graph. Both expose the same three methods. A facility further than 500 m from its nearest drivable node raises a mapping error. Facility points and snap distances approximate road access; they do not verify an emergency entrance. Vehicle availability and hospital capacity are simulated, and clocks and scores do not represent live response times.

## Task ownership

| Jira | Files | Deliverable |
| --- | --- | --- |
| GF-7 | graph_builder.py, build_from_pbf.py, data/ | Clean cached OSM driving graph, build scripts and synthetic fixture |
| GF-8 | locations.json, locations.py | Sourced coordinates for two hospitals and two dispatch bases, plus snapping |
| GF-9 | traffic.py | Time-of-day congestion, accidents and road closures |
| GF-10 | scenarios.py | Seeded, reachable emergency scenarios |
| GF-11 | environment.py, README.md | Shared interface used by solver and evaluation code |
| GF-12 | tests/test_env.py | Environment regression tests |
| GF-13 | integration.py, tests/test_integration.py | Common solver adapter and integration checks |

Facility coordinates carry per-record source links in `locations.json`. See [road data provenance and license](data/SOURCE.md) for the map boundary, source revision, filtering assumptions and rebuild commands.

## Connect another solver

Pass a callable `solve(graph, source, target)` to `route_mission`. The input is a directed simple graph with the fastest open edge for each node pair. Each edge retains its original `road_key`, distance and time. The callback returns ordered node IDs, or raises `networkx.NetworkXNoPath`. An empty path also represents failure. A malformed route raises `ValueError`. The adapter validates pickup and hospital legs and reports their combined keyed edges, metres and seconds. Dispatch chooses the ambulance and hospital IDs before calling this adapter.

```python
from environment import Environment
from integration import baseline, route_mission

env = Environment.from_map()
case = env.get_scenario(96)
snapshot = env.update_traffic(480, case.events)
trip = route_mission(snapshot, case, case.ambulances[0].id,
                     case.hospitals[0][0].id, solve=baseline)
print(trip.time_s, trip.distance_m, trip.nodes[trip.pickup_index])
```

The example uses NetworkX shortest path as a reference. ACO, PSO, Dijkstra and A* callers can provide their own callable on the same snapshot. To replan a remaining leg, pass a fresh snapshot through `solver_graph` and solve from the current node to the next outstanding stop.
