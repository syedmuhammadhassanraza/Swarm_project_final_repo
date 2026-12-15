"""Associate the facility catalogue with the nodes in one WGS84 driving graph."""
import json
from dataclasses import dataclass
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

CATALOGUE = Path(__file__).with_name("locations.json")


@dataclass(frozen=True)
class Facility:
    id: str
    kind: str
    node: int
    offset_m: float = 0.0


def distance_m(lat1, lon1, lat2, lon2):
    a = sin(radians(lat2-lat1)/2)**2
    a += cos(radians(lat1))*cos(radians(lat2))*sin(radians(lon2-lon1)/2)**2
    return 12_742_018 * asin(sqrt(min(1, a)))


def snap_facilities(graph, path=CATALOGUE, max_distance_m=500):
    if str(graph.graph.get("crs", "")).lower() != "epsg:4326" or not graph:
        raise ValueError("facility snapping requires a nonempty WGS84 graph")
    result = []
    for f in json.loads(Path(path).read_text(encoding="utf-8"))["facilities"]:
        offset, node = min((distance_m(f["lat"], f["lon"], d["y"], d["x"]), n)
                           for n, d in graph.nodes(data=True))
        if offset > max_distance_m:
            raise ValueError(f"{f['id']} nearest road node is {offset:.0f} m away")
        result.append(Facility(f["id"], f["kind"], node, offset))
    return tuple(result)

