"""Interactive emergency dispatch console and algorithm observability dashboard."""
from __future__ import annotations

import random
import time
from pathlib import Path
from math import cos, radians

import folium
import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from streamlit_folium import st_folium

from algorithms.aco import ACOConfig, AntColonyOptimizer
from algorithms.dijkstra_astar import astar, astar_with_trace, dijkstra, dijkstra_with_trace
from algorithms.pso import pso_with_trace
from dispatch.dispatch import Hospital, dispatch
from environment.environment import Environment
from environment.locations import Facility, distance_m
from visualization.map import build_map

st.set_page_config(page_title="Responda | Emergency Dispatch", page_icon="🚑", layout="wide")
st.markdown("""
<style>
:root { --ink:#17272a; --muted:#657579; --line:#e4e9e7; --green:#087e70; --green2:#e9f5f1; --amber:#c77d19; }
.stApp { background:#f4f7f5; color:var(--ink); }
.block-container { max-width:1480px; padding-top:1.4rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:#f9fbfa; border-right:1px solid var(--line); }
.hero { padding:1rem 0 .4rem 0; }
.eyebrow { color:var(--green); font-weight:750; letter-spacing:.12em; text-transform:uppercase; font-size:.72rem; }
.hero h1 { margin:.15rem 0 .25rem 0; font-size:2rem; color:#102a2b; }
.hero p { color:var(--muted); margin:0; }
.pill { display:inline-block; border:1px solid #cce5dc; color:#176c5d; background:#eff8f4; border-radius:99px; padding:.3rem .65rem; font-size:.76rem; font-weight:650; }
section[data-testid="stSidebar"] h2 { font-size:1rem; }
[data-testid="stMetric"] { background:white; border:1px solid var(--line); border-radius:14px; padding:.85rem 1rem; box-shadow:0 2px 8px #15352a08; }
[data-testid="stMetricLabel"] { color:#587075; }
div[data-testid="stTabs"] button { font-weight:650; }
div.stButton > button[kind="primary"] { background:#087e70; border-color:#087e70; border-radius:10px; min-height:2.9rem; font-weight:700; }
div.stButton > button { border-radius:9px; }
small, .muted { color:var(--muted); }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_environment():
    return Environment.available()

env = load_environment()
graph = env.get_graph()
using_osm = Path(__file__).parent.joinpath("environment", "data", "roads.graphml.gz").is_file()
facilities = list(env.facilities)
stations = [f for f in facilities if f.kind == "station"]
hospitals = [f for f in facilities if f.kind == "hospital"]

st.markdown(f"""
<div class="hero">
  <div class="eyebrow">Emergency response · route intelligence</div>
  <h1>Responda <span style="font-size:1rem;font-weight:500;color:#657579">Dispatch console</span></h1>
  <p>Pick an ambulance location and an emergency on the map. Compare route strategies, then see how limited fleet capacity changes assignments.</p>
</div>
""", unsafe_allow_html=True)
if using_osm:
    st.markdown('<span class="pill">OpenStreetMap road graph loaded</span>', unsafe_allow_html=True)
else:
    st.markdown('<span class="pill">Offline demo map · synthetic road grid</span>', unsafe_allow_html=True)
    st.caption("To use real Islamabad–Rawalpindi roads, build the included OSM road snapshot first. Clicks are snapped to the nearest road node in the loaded graph.")

# Set stable starter points while keeping them editable by map clicks.
start_node_default = stations[0].node if stations else next(iter(graph))
reachable_from_start = nx.descendants(graph, start_node_default) or set(graph.nodes)
incident_node_default = min(
    reachable_from_start,
    key=lambda n: distance_m(graph.nodes[start_node_default]["y"], graph.nodes[start_node_default]["x"], graph.nodes[n]["y"], graph.nodes[n]["x"]),
)
def node_latlon(node):
    data = graph.nodes[node]
    return {"lat": float(data["y"]), "lng": float(data["x"])}

if "start_point" not in st.session_state:
    st.session_state.start_point = node_latlon(start_node_default)
if "incident_point" not in st.session_state:
    st.session_state.incident_point = node_latlon(incident_node_default)
if "dispatch_results" not in st.session_state:
    st.session_state.dispatch_results = None

# Sidebar is the experiment control panel.
with st.sidebar:
    st.markdown("## Simulation controls")
    algorithms = st.multiselect("Algorithms to compare", ["ACO", "PSO", "Dijkstra", "A*"], default=["ACO", "PSO", "Dijkstra", "A*"], key="selected_algorithms")
    if "ACO" in algorithms:
        with st.expander("ACO parameters", expanded=True):
            ants = st.slider("Ants per iteration", 4, 80, 28, 4, help="Each ant constructs one candidate route per iteration.")
            iterations = st.slider("ACO iterations", 5, 100, 35, 5, key="aco_iterations")
            alpha = st.slider("Alpha · pheromone influence", 0.0, 3.0, 1.0, 0.1)
            beta = st.slider("Beta · travel-time influence", 0.0, 5.0, 2.0, 0.1)
            rho = st.slider("Rho · evaporation rate", 0.05, 0.9, 0.35, 0.05)
            aco_q = st.slider("Q · deposit strength", 0.1, 5.0, 1.0, 0.1)
    else:
        ants, iterations, alpha, beta, rho, aco_q = 28, 35, 1.0, 2.0, 0.35, 1.0
    if "PSO" in algorithms:
        with st.expander("PSO parameters", expanded=True):
            candidate_limit = st.slider("Candidate routes", 4, 60, 24, 4)
            swarm_size = st.slider("Particle swarm size", 4, 40, 12, 2)
            pso_iterations = st.slider("PSO iterations", 5, 80, 25, 5)
            pso_inertia = st.slider("PSO inertia", 0.0, 1.0, 0.4, 0.05)
            pso_c1 = st.slider("PSO cognitive coefficient", 0.0, 3.0, 2.0, 0.1)
            pso_c2 = st.slider("PSO social coefficient", 0.0, 3.0, 1.0, 0.1)
    else:
        candidate_limit, swarm_size, pso_iterations, pso_inertia, pso_c1, pso_c2 = 24, 12, 25, 0.4, 2.0, 1.0
    random_seed = st.number_input("Random seed", 0, 999999, 42, 1, help="Used by stochastic algorithms and reproducible scenarios.")
    st.markdown("**Traffic simulation**")
    minute = st.slider("Simulated local time", 0, 1439, 510, 15, format="%d min")
    delay_factor = st.slider("Incident road delay", 1.0, 4.0, 1.8, 0.1)
    close_road = st.checkbox("Close one route segment and reroute")
    if close_road:
        st.caption("The closure is applied to the first edge of the initial fastest route for the response leg.")
    st.divider()
    st.caption("All traffic changes are simulated. Ambulance counts and hospital capacities are scenario inputs, not live operational data.")

previous_algorithms = st.session_state.get("previous_algorithms")
if previous_algorithms is not None and previous_algorithms != algorithms:
    st.session_state.dispatch_results = None
st.session_state.previous_algorithms = list(algorithms)

# Locate selected map coordinates on the same graph every solver uses.
def snap_point(point):
    lat, lon = float(point["lat"]), float(point["lng"])
    node = min(graph.nodes, key=lambda n: distance_m(lat, lon, graph.nodes[n]["y"], graph.nodes[n]["x"]))
    distance = distance_m(lat, lon, graph.nodes[node]["y"], graph.nodes[node]["x"])
    return node, distance

def simulation_graph():
    """Return one shared peak-hour snapshot with a reproducible delay/closure."""
    original = env.update_traffic(int(minute))
    fastest_before = dijkstra(original, start_node, incident_node, weight="travel_time_s")
    current = original.copy()
    disrupted_edge = fastest_before.edges[0] if fastest_before.success and fastest_before.edges else None
    if disrupted_edge is not None:
        u, v, key = disrupted_edge
        if delay_factor > 1:
            current[u][v][key]["travel_time_s"] *= float(delay_factor)
            current[u][v][key]["traffic_factor"] = current[u][v][key].get("traffic_factor", 1.0) * float(delay_factor)
        if close_road:
            current.remove_edge(u, v, key)
    fastest_after = dijkstra(current, start_node, incident_node, weight="travel_time_s")
    return current, fastest_before, fastest_after, disrupted_edge

start_node, start_offset = snap_point(st.session_state.start_point)
incident_node, incident_offset = snap_point(st.session_state.incident_point)

def picker_map():
    coords = [node_latlon(n) for n in graph.nodes]
    center = [sum(c["lat"] for c in coords)/len(coords), sum(c["lng"] for c in coords)/len(coords)]
    fmap = folium.Map(location=center, zoom_start=13 if using_osm else 15, control_scale=True, tiles="OpenStreetMap")
    for key, label, color in (("start_point", "Ambulance start", "#087e70"), ("incident_point", "Emergency", "#d95742")):
        point = st.session_state[key]
        folium.Marker([point["lat"], point["lng"]], tooltip=label, icon=folium.Icon(color="green" if color == "#087e70" else "red", icon="plus" if "Emergency" in label else "ambulance", prefix="fa")).add_to(fmap)
    return fmap

def draw_reasoning_graph(current_graph, route, evaluated_edges=()):
    """Draw a compact local road subgraph: chosen path, evaluated alternatives and nearby links."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    route = list(route or [])
    focus_path = route[:8]
    selected_edges = set(zip(focus_path, focus_path[1:]))
    nodes = set(focus_path)
    for node in focus_path[:6]:
        for neighbor in current_graph.neighbors(node):
            if len(nodes) >= 38:
                break
            nodes.add(neighbor)
        if len(nodes) >= 38:
            break
    considered = []
    for edge in evaluated_edges:
        if len(considered) >= 140:
            break
        if len(edge) >= 2:
            u, v = edge[0], edge[1]
            if u in nodes or v in nodes:
                if len(nodes) < 38:
                    nodes.update((u, v))
                considered.append((u, v))
    mini = nx.DiGraph()
    mini.add_nodes_from((n, current_graph.nodes[n]) for n in nodes)
    edge_iter = current_graph.edges(data=True)
    for u, v, data in edge_iter:
        if u in nodes and v in nodes:
            previous = mini.get_edge_data(u, v)
            if previous is None or data.get("travel_time_s", float("inf")) < previous.get("travel_time_s", float("inf")):
                mini.add_edge(u, v, **data)
    if not mini.nodes:
        st.caption("No local road links are available to draw for this route.")
        return
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=130)
    pos = {n: (float(d["x"]) * cos(radians(float(d["y"]))), float(d["y"])) for n, d in mini.nodes(data=True)}
    nx.draw_networkx_edges(mini, pos, ax=ax, edge_color="#c4ceca", width=1.0, arrows=False, alpha=.9)
    considered_set = set(considered) - selected_edges
    eval_present = [(u, v) for u, v in considered_set if mini.has_edge(u, v)]
    if eval_present:
        nx.draw_networkx_edges(mini, pos, ax=ax, edgelist=eval_present, edge_color="#dfa54b", width=2.0, style="dashed", arrows=False)
    chosen_present = [(u, v) for u, v in selected_edges if mini.has_edge(u, v)]
    if chosen_present:
        nx.draw_networkx_edges(mini, pos, ax=ax, edgelist=chosen_present, edge_color="#087e70", width=3.4, arrows=False)
    ordinary = list(set(mini.nodes) - set(focus_path))
    if ordinary:
        nx.draw_networkx_nodes(mini, pos, nodelist=ordinary, node_size=24, node_color="#b9c5c1", ax=ax)
    route_nodes = [n for n in focus_path if n in mini]
    if route_nodes:
        colors = ["#087e70" if i == 0 else "#d95742" if i == len(route_nodes)-1 else "#35a28b" for i, _ in enumerate(route_nodes)]
        nx.draw_networkx_nodes(mini, pos, nodelist=route_nodes, node_size=75, node_color=colors, edgecolors="white", linewidths=.7, ax=ax)
        labels = {node: ("S" if i == 0 else ("I" if len(focus_path) == len(route) else "…") if i == len(route_nodes)-1 else str(i)) for i, node in enumerate(route_nodes)}
        nx.draw_networkx_labels(mini, pos, labels=labels, font_size=7, font_color="#183331", ax=ax)
    legend = [Line2D([0],[0],color="#c4ceca",lw=1.5,label="road link"),
              Line2D([0],[0],color="#dfa54b",lw=2,ls="--",label="evaluated alternative"),
              Line2D([0],[0],color="#087e70",lw=3,label="chosen path")]
    ax.legend(handles=legend, loc="upper right", frameon=False, ncol=3, fontsize=8)
    ax.set_title("Local route search · first 7 hops", loc="left", fontsize=10, color="#284744")
    ax.axis("off")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True, use_container_width=True)
    plt.close(fig)

tab_map, tab_algorithms, tab_fleet = st.tabs(["Dispatch map", "Algorithm lab", "Fleet & allocation"])
with tab_map:
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.markdown("### Select locations")
        mode = st.radio("Map click sets", ["Ambulance start", "Emergency location"], horizontal=True, key="click_mode")
        st.caption("Click anywhere in the displayed map area. The point is snapped to the nearest connected road node.")
        clicked = st_folium(picker_map(), height=470, width=None, key="location_picker_" + mode.replace(" ", "_"), returned_objects=["last_clicked"])
        if clicked and clicked.get("last_clicked"):
            current = clicked["last_clicked"]
            signature = (round(current["lat"], 6), round(current["lng"], 6), mode)
            if st.session_state.get("last_map_click") != signature:
                key = "start_point" if mode == "Ambulance start" else "incident_point"
                st.session_state[key] = {"lat": current["lat"], "lng": current["lng"]}
                st.session_state.last_map_click = signature
                st.session_state.dispatch_results = None
                st.rerun()
    with right:
        st.markdown("### Current call")
        st.markdown(f"**Road graph**  ·  {graph.number_of_nodes():,} nodes  ·  {graph.number_of_edges():,} directed links")
        st.markdown(f"**Ambulance start**  ·  road node `{start_node}`  ·  snapped {start_offset:.0f} m")
        st.markdown(f"**Emergency location**  ·  road node `{incident_node}`  ·  snapped {incident_offset:.0f} m")
        st.markdown("**Selected coordinates**")
        st.code(f"Ambulance  {st.session_state.start_point['lat']:.5f}, {st.session_state.start_point['lng']:.5f}\nEmergency  {st.session_state.incident_point['lat']:.5f}, {st.session_state.incident_point['lng']:.5f}")
        st.info("The nearest reachable listed hospital is selected for transport. Hospital bed limits can be changed in Fleet & allocation.")
        st.caption("Comparing: " + (", ".join(algorithms) if algorithms else "select an algorithm in Simulation controls"))
        run = st.button("Optimize routes & allocate calls", type="primary", use_container_width=True)

    def solve_leg(algo, current_graph, source, target):
        started = time.perf_counter()
        if algo == "ACO":
            solver = AntColonyOptimizer(current_graph, ACOConfig(ants=ants, iterations=iterations, alpha=alpha, beta=beta, rho=rho, q=aco_q, seed=int(random_seed)))
            result = solver.solve(source, target)
            return {"path": result["path"], "cost": result["cost"], "length": sum(min(current_graph[u][v].values(), key=lambda d: d.get("travel_time_s", float("inf")))["length"] for u, v in zip(result["path"], result["path"][1:])) if result["path"] else float("inf"), "runtime": time.perf_counter()-started, "aco": result, "trace": result, "success": result["success"]}
        if algo == "PSO":
            route, history, trace = pso_with_trace(current_graph, source, target, weight="travel_time_s", candidate_limit=candidate_limit, swarm_size=swarm_size, iterations=pso_iterations, inertia=pso_inertia, c1=pso_c1, c2=pso_c2, seed=int(random_seed))
            return {"path": list(route.nodes), "cost": route.travel_time_s, "length": route.length_m, "runtime": time.perf_counter()-started, "history": list(history), "trace": trace, "success": route.success}
        route, trace = (dijkstra_with_trace if algo == "Dijkstra" else astar_with_trace)(current_graph, source, target, weight="travel_time_s")
        return {"path": list(route.nodes), "cost": route.travel_time_s, "length": route.length_m, "runtime": time.perf_counter()-started, "trace": trace, "success": route.success}

    if run:
        if not algorithms:
            st.warning("Choose at least one routing algorithm.")
        elif max(start_offset, incident_offset) > (1200 if using_osm else 1500):
            st.error("One selected point is too far from the loaded road network. Click within the road coverage area or build the OSM graph.")
        else:
            # A shared graph snapshot keeps every algorithm on identical traffic costs.
            traffic_graph, original_leg, rerouted_leg, disrupted_edge = simulation_graph()
            records = {}
            for algo in algorithms:
                first = solve_leg(algo, traffic_graph, start_node, incident_node)
                if first["success"]:
                    # Choose the quickest hospital that has simulated capacity.
                    hospital_options = []
                    for facility in hospitals:
                        leg = dijkstra(traffic_graph, incident_node, facility.node, weight="travel_time_s")
                        if leg.success:
                            hospital_options.append((leg.travel_time_s, facility, leg))
                    if hospital_options:
                        _, chosen_hospital, hospital_leg = min(hospital_options, key=lambda x: x[0])
                        second = solve_leg(algo, traffic_graph, incident_node, chosen_hospital.node)
                        route = first["path"] + second["path"][1:] if second["success"] else []
                        records[algo] = {"route": route, "travel_time": first["cost"] + second["cost"], "length": first["length"] + second["length"], "runtime": first["runtime"] + second["runtime"], "first_leg": first, "hospital": chosen_hospital}
                    else:
                        records[algo] = {"route": [], "travel_time": float("inf"), "length": float("inf"), "runtime": first["runtime"], "first_leg": first, "hospital": None}
                else:
                    records[algo] = {"route": [], "travel_time": float("inf"), "length": float("inf"), "runtime": first["runtime"], "first_leg": first, "hospital": None}
            st.session_state.dispatch_results = {"records": records, "graph": traffic_graph, "start": start_node, "incident": incident_node, "minute": minute, "closed": close_road, "original_leg": original_leg, "rerouted_leg": rerouted_leg, "disrupted_edge": disrupted_edge, "algorithms": list(algorithms)}

    results_state = st.session_state.dispatch_results
    if results_state:
        records = results_state["records"]
        st.divider()
        st.markdown("### Route comparison")
        cards = st.columns(max(1, len(records)))
        for card, (name, item) in zip(cards, records.items()):
            card.metric(name, f"{item['travel_time']/60:.1f} min" if item["route"] else "No route")
            card.caption(f"{item['length']/1000:.2f} km · {item['runtime']*1000:.1f} ms")
        original_leg, rerouted_leg = results_state["original_leg"], results_state["rerouted_leg"]
        before_label = f"{original_leg.travel_time_s/60:.1f} min · {len(original_leg.nodes)} nodes" if original_leg.success else "no route"
        after_label = f"{rerouted_leg.travel_time_s/60:.1f} min · {len(rerouted_leg.nodes)} nodes" if rerouted_leg.success else "no route"
        event_label = f"segment {results_state['disrupted_edge']}" if results_state["disrupted_edge"] else "no reachable segment to disrupt"
        st.info(f"**Dynamic reroute** · fastest route before: {before_label} → after simulated delay/closure on {event_label}: {after_label}. Recalculation: {rerouted_leg.runtime_s*1000:.1f} ms.")
        with st.expander("Inspect original and updated response paths"):
            st.code(f"Before  {' → '.join(map(str, original_leg.nodes)) if original_leg.success else 'No route'}\nAfter   {' → '.join(map(str, rerouted_leg.nodes)) if rerouted_leg.success else 'No route'}")
        map_routes = {name: item["route"] for name, item in records.items() if item["route"]}
        hospital_selected = next((r["hospital"].node for r in records.values() if r["hospital"]), incident_node)
        if map_routes:
            fmap = build_map(results_state["graph"], map_routes, start_node, incident_node, hospital_selected)
            components.html(fmap.get_root().render(), height=500, scrolling=False)
        if results_state["closed"]:
            st.warning("A road segment was closed before the algorithms ran. The displayed routes were recalculated on the changed graph.")

with tab_algorithms:
    state = st.session_state.dispatch_results
    st.markdown("### Algorithm verifier")
    st.caption("Inspect the candidate paths or search frontier, the rule used to choose the winning route, and a small graph of evaluated links.")
    if not state:
        st.info("Run a route comparison in Dispatch map. The verifier will show only the algorithms included in that run.")
    else:
        inspect_options = ["ACO", "PSO", "Dijkstra", "A*"]
        available = list(state["records"])
        default_index = inspect_options.index(available[0]) if available else 0
        algorithm_name = st.selectbox("Algorithm to inspect", inspect_options, index=default_index, key="algorithm_inspect")
        if algorithm_name not in state["records"]:
            st.info(f"{algorithm_name} is available, but was not included in the last route comparison. Select it under Algorithms to compare and run the routes to inspect its search trace.")
        else:
            record = state["records"][algorithm_name]
            first_leg = record["first_leg"]
            if not first_leg["success"]:
                st.warning(f"{algorithm_name} did not find a path for this response leg in the current traffic snapshot.")
            elif algorithm_name == "ACO":
                aco = first_leg["trace"]
                one, two, three, four = st.columns(4)
                one.metric("Ants / iteration", ants)
                two.metric("Iterations", iterations)
                three.metric("Best response leg (min)", f"{aco['cost']/60:.2f}")
                four.metric("Route found", "Yes")
                st.markdown("**Why a hop was chosen**  \n`P(i → j) ∝ τ(i,j)^α × η(i,j)^β`, where η favors low current travel time and progress toward the destination. After each iteration, pheromone evaporates by ρ and successful ants deposit `Q / route_cost`.")
                chart_data = pd.DataFrame([{"iteration": r["iteration"], "best route (s)": r["best_cost"], "mean pheromone": r["pheromone_mean"], "valid ants": r["valid_ants"]} for r in aco["iterations"]]).set_index("iteration")
                st.markdown("**Convergence · best route cost**")
                st.line_chart(chart_data[["best route (s)"]], height=190)
                st.markdown("**Successful ant routes per iteration**")
                st.area_chart(chart_data[["valid ants"]], height=130)
                selected_iteration = st.slider("Inspect iteration", 1, len(aco["iterations"]), len(aco["iterations"]), key="aco_iter_inspect")
                iteration_data = aco["iterations"][selected_iteration-1]
                detail_a, detail_b, detail_c = st.columns(3)
                detail_a.metric("Valid ant routes", f"{iteration_data['valid_ants']} / {ants}")
                detail_b.metric("Mean pheromone", f"{iteration_data['pheromone_mean']:.6f}")
                detail_c.metric("Evaporation drop", f"{iteration_data['evaporation_drop']:.6f}")
                ant_rows = [{"Ant": ant["ant"], "Found route": ant["success"], "Cost (s)": round(ant["cost"], 2) if ant["success"] else None, "Hops": max(0, len(ant["path"])-1)} for ant in iteration_data["ants"]]
                st.markdown("**Paths evaluated by the ants**")
                st.dataframe(pd.DataFrame(ant_rows), hide_index=True, use_container_width=True)
                ant_num = st.selectbox("Show ant path", [a["ant"] for a in iteration_data["ants"]], index=0, key="ant_inspect")
                ant = iteration_data["ants"][ant_num-1]
                st.code(" → ".join(map(str, ant["path"])) if ant["path"] else "No complete path this iteration")
                considered = []
                if ant["decisions"]:
                    decision = st.selectbox("Inspect path decision", list(range(1, len(ant["decisions"])+1)), key="ant_step")
                    step = ant["decisions"][decision-1]
                    st.caption(f"At node {step['from']}, the ant chose {step['selected']}. The table shows the probability, pheromone, edge time and goal estimate for every available next hop.")
                    st.dataframe(pd.DataFrame(step["options"]), hide_index=True, use_container_width=True)
                    for action in ant["decisions"]:
                        considered.extend((action["from"], option["node"]) for option in action["options"])
                else:
                    st.caption("To keep large runs responsive, detailed transition probabilities are saved for Ant 1; paths and costs above are shown for every ant.")
                pheromone_rows = [{"iteration": r["iteration"], "mean": r["pheromone_mean"], "evaporation drop": r["evaporation_drop"], "deposit rise": r["deposit_rise"]} for r in aco["iterations"]]
                with st.expander("Pheromone evaporation and deposits", expanded=True):
                    st.line_chart(pd.DataFrame(pheromone_rows).set_index("iteration"), height=230)
                    st.caption(f"Iteration {selected_iteration}: evaporation removed {iteration_data['evaporation_drop']:.6f} from the network mean; ant deposits added {iteration_data['deposit_rise']:.6f}. ρ={rho:.2f}, Q={aco_q:.2f}.")
                st.markdown("**Evaluated road links around the chosen path**")
                draw_reasoning_graph(state["graph"], ant["path"], considered)
            elif algorithm_name == "PSO":
                trace = first_leg["trace"]
                candidate_routes = trace["candidate_routes"]
                selected_candidate = trace["selected_candidate"]
                best_candidate = next((c for c in candidate_routes if c["candidate"] == selected_candidate), None)
                one, two, three = st.columns(3)
                one.metric("Route candidates", len(candidate_routes))
                two.metric("Particle swarm", swarm_size)
                three.metric("Chosen candidate (min)", str(selected_candidate + 1) if selected_candidate is not None else "—")
                st.markdown("**Fitness rule**  \nParticles point to a candidate simple route. Fitness is its travel time; personal best and global best move toward the lowest-time candidate discovered by the swarm.")
                if best_candidate:
                    st.success(f"Global best selected candidate {selected_candidate+1}: {best_candidate['travel_time_s']:.1f} s, {best_candidate['length_m']:.0f} m.")
                candidate_rows = [{"Candidate": c["candidate"]+1, "Travel time (s)": round(c["travel_time_s"], 2), "Length (m)": round(c["length_m"], 1), "Hops": len(c["path"])-1, "Chosen": c["candidate"] == selected_candidate} for c in candidate_routes]
                st.markdown("**Candidate paths evaluated**")
                st.dataframe(pd.DataFrame(candidate_rows).sort_values("Travel time (s)"), hide_index=True, use_container_width=True)
                st.line_chart(pd.DataFrame({"best candidate cost (s)": first_leg["history"]}), height=190)
                swarm_trace = trace["iterations"]
                inspected = st.slider("Inspect particle iteration", 0, len(swarm_trace)-1, len(swarm_trace)-1, key="pso_inspect_iteration")
                particle_rows = []
                for particle in swarm_trace[inspected]["particles"]:
                    candidate_index = int(particle["candidate"][0])
                    pbest_index = int(particle["personal_best"][0])
                    gbest_index = int(particle["global_best"][0])
                    particle_rows.append({"Particle": particle["particle"], "Current candidate": candidate_index+1, "Current time (s)": round(candidate_routes[candidate_index]["travel_time_s"], 2), "Personal best": pbest_index+1, "Global best": gbest_index+1})
                st.caption(f"Iteration {inspected}: global-best fitness {swarm_trace[inspected]['global_best_fitness']:.1f} s.")
                st.dataframe(pd.DataFrame(particle_rows), hide_index=True, use_container_width=True)
                st.markdown("**Chosen route graph**")
                pso_edges = [(u, v) for c in candidate_routes for u, v in zip(c["path"], c["path"][1:])]
                draw_reasoning_graph(state["graph"], first_leg["path"], pso_edges)
            else:
                trace = first_leg["trace"]
                expanded = trace["expanded"]
                evaluated = trace["evaluated_edges"]
                one, two, three = st.columns(3)
                one.metric("Expanded nodes", trace["settled_count"])
                two.metric("Evaluated road links", len(evaluated))
                three.metric("Response leg (min)", f"{first_leg['cost']/60:.2f}")
                st.markdown(f"**Selection rule**  \n{algorithm_name} expands the frontier node with the smallest `{trace['priority_rule']}`. Each evaluated edge is accepted only when it improves the known travel-time cost to that node.")
                expanded_rows = [{"Order": i+1, **row} for i, row in enumerate(expanded[:80])]
                st.markdown("**Search frontier · first 80 expanded nodes**")
                st.dataframe(pd.DataFrame(expanded_rows), hide_index=True, use_container_width=True)
                st.markdown("**Road links considered and relaxation decisions**")
                st.dataframe(pd.DataFrame(evaluated[:120]), hide_index=True, use_container_width=True)
                st.markdown("**Chosen path graph**")
                draw_reasoning_graph(state["graph"], first_leg["path"], [(e["from"], e["to"]) for e in evaluated])

with tab_fleet:
    st.markdown("### Fleet availability and incident allocation")
    st.caption("Create a burst of calls and restrict the available vehicles. The dispatcher assigns each ambulance once, respects receiving capacity, and leaves excess calls explicitly unassigned.")
    fa, fb, fc = st.columns(3)
    available_at_selected = fa.slider("Ambulances at selected start", 0, 5, 1)
    standby_a = fb.slider("Standby at CARES base", 0, 5, 1)
    standby_b = fc.slider("Standby at Rescue base", 0, 5, 1)
    demand = st.slider("Simultaneous emergency calls", 1, 10, 4)
    caps = st.columns(len(hospitals))
    hospital_caps = {}
    for col, facility in zip(caps, hospitals):
        hospital_caps[facility.id] = col.slider(f"Capacity · {facility.id}", 0, 10, 3, key=f"cap_{facility.id}")
    if st.button("Simulate fleet assignment", type="primary"):
        ambulance_sources = {}
        for index in range(available_at_selected):
            ambulance_sources[f"Unit {len(ambulance_sources)+1}"] = start_node
        for count, facility in ((standby_a, stations[0] if stations else None), (standby_b, stations[-1] if stations else None)):
            if facility:
                for _ in range(count):
                    ambulance_sources[f"Unit {len(ambulance_sources)+1}"] = facility.node
        hospital_map = {f.id: Hospital(f.node, hospital_caps[f.id]) for f in hospitals}
        available_hospital_nodes = [h.node for h in hospitals if hospital_caps[h.id] > 0]
        reachable = []
        source_nodes = list(ambulance_sources.values()) or [start_node]
        reach = set().union(*(nx.descendants(graph, node) | {node} for node in source_nodes))
        deliverable = set().union(*(nx.ancestors(graph, node) | {node} for node in available_hospital_nodes)) if available_hospital_nodes else set()
        incident_candidates = sorted((reach & deliverable) - {start_node})
        if incident_node in incident_candidates:
            reachable.append(incident_node)
        reachable.extend(n for n in incident_candidates if n != incident_node)
        rng = random.Random(int(random_seed))
        chosen = [incident_node] + rng.sample([n for n in reachable if n != incident_node], k=min(max(0, demand-1), max(0, len(reachable)-1))) if reachable else []
        incident_jobs = {f"Call {i+1}": node for i, node in enumerate(chosen[:demand])}
        if not ambulance_sources:
            st.session_state.fleet_result = None
            st.error("No ambulances are available. Every emergency call remains unassigned.")
        elif not incident_jobs:
            st.session_state.fleet_result = None
            st.error("No calls can reach a hospital with the current capacity settings.")
        else:
            fleet_graph, _, _, _ = simulation_graph()
            st.session_state.fleet_result = dispatch(fleet_graph, ambulance_sources, incident_jobs, hospital_map, weight="travel_time_s", seed=int(random_seed), swarm_size=24, iterations=35)
            st.session_state.fleet_meta = {"fleet": len(ambulance_sources), "demand": demand, "jobs": incident_jobs}
    if st.session_state.get("fleet_result"):
        outcome = st.session_state.fleet_result
        meta = st.session_state.fleet_meta
        a,b,c = st.columns(3)
        a.metric("Available units", meta["fleet"])
        b.metric("Calls served", len(outcome.assignments), f"of {len(meta['jobs'])} calls")
        c.metric("Calls waiting", len(outcome.unassigned))
        rows = [{"Call": x.incident, "Ambulance": x.ambulance, "Hospital": x.hospital, "Response (min)": round(x.response.travel_time_s/60, 2), "Transport (min)": round(x.transport.travel_time_s/60, 2)} for x in outcome.assignments]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        if outcome.unassigned:
            st.warning("Unassigned calls: " + ", ".join(outcome.unassigned) + ". They remain queued because vehicles or receiving capacity are exhausted.")
        else:
            st.success("Every generated call received an available ambulance and a hospital with remaining capacity.")
        st.caption(f"Assignment runtime: {outcome.runtime_s*1000:.1f} ms · availability and bed limits are simulated inputs.")

