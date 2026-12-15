"""Repeatable emergency inputs. No live patient, fleet or bed data is used."""
from dataclasses import dataclass
from random import Random

import networkx as nx

from .locations import Facility
from .traffic import RoadEvent


@dataclass(frozen=True)
class Scenario:
    seed: int
    incident: int
    ambulances: tuple[Facility, ...]  # one available simulated vehicle per station
    hospitals: tuple[tuple[Facility, int], ...]  # remaining simulated places
    events: tuple[RoadEvent, ...]


def make_scenario(base, facilities, seed=96):
    rng = Random(seed)
    ordered = sorted(facilities, key=lambda f: f.id)
    stations = [f for f in ordered if f.kind == "station"]
    hospitals = [f for f in ordered if f.kind == "hospital"]
    if not stations or not hospitals:
        raise ValueError("at least one station and one hospital are required")
    reachable = set().union(*(nx.descendants(base, f.node) | {f.node} for f in stations))
    can_transport = set().union(*(nx.ancestors(base, f.node) | {f.node} for f in hospitals))
    candidates = sorted((reachable & can_transport) - {f.node for f in ordered})
    if not candidates:
        raise ValueError("no incident reachable on both legs")
    incident = rng.choice(candidates)
    inbound = nx.ancestors(base, incident)
    outbound = nx.descendants(base, incident)
    ambulances = tuple(f for f in stations if f.node in inbound)
    capacities = tuple((f, rng.randint(1, 4)) for f in hospitals if f.node in outbound)
    edges = sorted(base.edges(keys=True))
    selected = rng.sample(edges, min(2, len(edges)))
    events = tuple(RoadEvent(edge, 480, 540, kind) for edge, kind in
                   zip(selected, ("accident", "closure")))
    return Scenario(seed, incident, ambulances, capacities, events)

