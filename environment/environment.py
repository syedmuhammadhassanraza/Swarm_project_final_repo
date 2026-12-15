from functools import lru_cache
from .graph_builder import CACHE, demo_graph, load_graph
from .locations import Facility, snap_facilities
from .scenarios import make_scenario
from .traffic import traffic_snapshot

class Environment:
    def __init__(self, base, facilities):
        self._base = base.copy()
        self.facilities = tuple(facilities)

    @classmethod
    def from_map(cls, path=CACHE):
        graph = load_graph(path)
        return cls(graph, snap_facilities(graph))

    @classmethod
    def demo(cls):
        facilities = (Facility("station-a", "station", 0), Facility("station-b", "station", 49),
                      Facility("hospital-a", "hospital", 9), Facility("hospital-b", "hospital", 40))
        return cls(demo_graph(), facilities)

    @classmethod
    def available(cls):
        """Load the built OSM snapshot when present, otherwise use the offline fixture."""
        if CACHE.is_file():
            return cls.from_map()
        return cls.demo()

    def get_graph(self):
        return self._base.copy()

    def update_traffic(self, t, events=()):
        return traffic_snapshot(self._base, t, events)

    def get_scenario(self, seed=96):
        return make_scenario(self._base, self.facilities, seed)

@lru_cache(maxsize=1)
def _default():
    return Environment.from_map()

def get_graph(): return _default().get_graph()
def update_traffic(t, events=()): return _default().update_traffic(t, events)
def get_scenario(seed=96): return _default().get_scenario(seed)

