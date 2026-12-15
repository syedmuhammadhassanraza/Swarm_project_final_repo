"""GF-38: Render graph-node routes using Folium (OSMnx x/y in WGS84)."""
from pathlib import Path
import folium

COLORS = {'ACO':'red', 'PSO':'blue', 'Dijkstra':'green', 'A*':'purple'}

def coordinates(graph, node):
    data = graph.nodes[node]
    lat, lon = float(data['y']), float(data['x'])
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError('Use an unprojected WGS84 graph.')
    return lat, lon

def build_map(graph, routes, start, incident, hospital):
    """routes maps algorithm names to complete node paths via the incident."""
    points = [coordinates(graph, n) for n in (start, incident, hospital)]
    result = folium.Map(location=points[1], zoom_start=12)
    for point, label, color in zip(points, ('Ambulance', 'Incident', 'Hospital'), ('blue','orange','green')):
        folium.Marker(point, tooltip=label, icon=folium.Icon(color=color)).add_to(result)
    bounds = list(points)
    for name, route in routes.items():
        if route is None or len(route) == 0:
            continue
        if route[0] != start or route[-1] != hospital or incident not in route:
            raise ValueError(f'{name}: route must go from ambulance via incident to hospital.')
        if any(not graph.has_edge(u,v) for u,v in zip(route, route[1:])):
            raise ValueError(f'{name}: disconnected route.')
        locations = [coordinates(graph,n) for n in route]
        bounds.extend(locations)
        layer = folium.FeatureGroup(name=name)
        folium.PolyLine(locations, color=COLORS.get(name,'gray'), weight=5, opacity=.75, tooltip=name).add_to(layer)
        layer.add_to(result)
    result.fit_bounds(bounds)
    folium.LayerControl().add_to(result)
    return result

def save_map(graph, routes, start, incident, hospital, filename='results/routes.html'):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    build_map(graph,routes,start,incident,hospital).save(str(path))
    return path
