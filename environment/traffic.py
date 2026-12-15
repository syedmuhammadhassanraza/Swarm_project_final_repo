"""Independent traffic snapshots from absolute simulation minutes (local time)."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class RoadEvent:
    edge: tuple[int, int, int]
    start: int
    end: int
    kind: str
    factor: float = 2.0

    def __post_init__(self):
        if self.kind not in {"accident", "closure"} or not 0 <= self.start < self.end:
            raise ValueError("invalid event type or interval")
        if not isfinite(self.factor) or self.factor < 1:
            raise ValueError("delay factor must be finite and >= 1")


def traffic_snapshot(base, minute, events=()):
    if not isinstance(minute, int) or minute < 0:
        raise ValueError("minute must be a nonnegative integer")
    minute_of_day = minute % 1440
    peak = 420 <= minute_of_day < 540 or 960 <= minute_of_day < 1140
    snapshot = base.copy()
    # For simultaneous accidents on one edge, use the worst delay.
    delays, closed = {}, set()
    for event in events:
        if not base.has_edge(*event.edge):
            raise ValueError(f"unknown event edge: {event.edge}")
        if event.start <= minute < event.end:
            if event.kind == "closure":
                closed.add(event.edge)
            else:
                delays[event.edge] = max(delays.get(event.edge, 1), event.factor)
    snapshot.remove_edges_from(closed)
    for u, v, k, d in snapshot.edges(keys=True, data=True):
        roads = d.get("highway", "")
        roads = [roads] if isinstance(roads, str) else roads
        arterial = any(r in {"trunk", "primary", "secondary"} for r in roads)
        congestion = (1.6 if arterial else 1.25) if peak else 1.0
        factor = congestion * delays.get((u, v, k), 1.0)
        d.update(traffic_factor=factor, travel_time_s=d["base_time_s"] * factor)
    snapshot.graph["minute"] = minute
    return snapshot
