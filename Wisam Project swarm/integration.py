"""Bridge node-path solvers to a common two-leg ambulance route."""
import argparse
from dataclasses import dataclass
import networkx as nx

from environment import Environment


@dataclass(frozen=True)
class Route:
    nodes: tuple
    edges: tuple
    time_s: float
    distance_m: float
    pickup_index: int


def solver_graph(snapshot):
    """Choose the fastest open parallel edge for each directed node pair."""
    simple = nx.DiGraph(**snapshot.graph)
    simple.add_nodes_from(snapshot.nodes(data=True))
    for u, v, key, d in snapshot.edges(keys=True, data=True):
        rank = (d["travel_time_s"], d["length"], key)
        old = simple.get_edge_data(u, v)
        if old is None or rank < (old["travel_time_s"], old["length"], old["road_key"]):
            if old is not None:
                simple.remove_edge(u, v)
            simple.add_edge(u, v, **{**d, "road_key": key})
    return simple


def route_mission(snapshot, scenario, ambulance_id, hospital_id, solve):
    """solve(graph, source, target) returns ordered node IDs or raises NetworkXNoPath."""
    vehicles = {f.id: f.node for f in scenario.ambulances}
    hospitals = {f.id: f.node for f, slots in scenario.hospitals if slots > 0}
    if ambulance_id not in vehicles or hospital_id not in hospitals:
        raise ValueError("ambulance unavailable or hospital ineligible")
    graph = solver_graph(snapshot)
    start, pickup, end = vehicles[ambulance_id], scenario.incident, hospitals[hospital_id]
    legs = []
    for a, b in [(start, pickup), (pickup, end)]:
        path = tuple(solve(graph, a, b))
        if not path:
            raise nx.NetworkXNoPath(f"no route from {a} to {b}")
        if path[0] != a or path[-1] != b or not nx.is_path(graph, path):
            raise ValueError(f"solver returned an invalid leg from {a} to {b}")
        legs.append(path)
    nodes = legs[0] + legs[1][1:]
    edges = tuple((a, b, graph[a][b]["road_key"]) for a, b in zip(nodes, nodes[1:]))
    return Route(nodes, edges, sum(snapshot.edges[e]["travel_time_s"] for e in edges),
                 sum(snapshot.edges[e]["length"] for e in edges), len(legs[0])-1)


def baseline(graph, source, target):
    return nx.shortest_path(graph, source, target, weight="travel_time_s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="use the 50-node synthetic fixture")
    parser.add_argument("--seed", type=int, default=96)
    parser.add_argument("--minute", type=int, default=480)
    args = parser.parse_args()
    env = Environment.demo() if args.demo else Environment.from_map()
    sc = env.get_scenario(args.seed)
    graph = env.update_traffic(args.minute, sc.events)
    ambulance, hospital = sc.ambulances[0], sc.hospitals[0][0]
    try:
        trip = route_mission(graph, sc, ambulance.id, hospital.id, baseline)
    except nx.NetworkXNoPath as exc:
        print(f"No feasible journey for this assignment: {exc}")
    else:
        print(f"{ambulance.id} -> incident {sc.incident} -> {hospital.id}: "
              f"{len(trip.edges)} road segments, {trip.distance_m:.0f} m, {trip.time_s:.1f} s")
