"""Offline alternative to Overpass: crop a local Geofabrik Pakistan OSM PBF."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import osmnx as ox
import osmium

from graph_builder import BBOX, CACHE, SPEEDS, clean_graph, save_graph

# Public motor roads suitable for this classroom simulation.
ROAD_TYPES = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
             "residential", "living_street", "motorway_link", "trunk_link", "primary_link",
             "secondary_link", "tertiary_link", "road"}


def read_roads(path):
    w, s, e, n = BBOX
    nodes = {}
    for node in osmium.FileProcessor(str(path), osmium.osm.NODE):
        lon, lat = node.location.lon, node.location.lat
        if w <= lon <= e and s <= lat <= n:
            nodes[node.id] = (lon, lat)
    xml = ET.Element("osm", version="0.6", generator="Group F study-area extract")
    for nid, (lon, lat) in nodes.items():
        ET.SubElement(xml, "node", id=str(nid), lat=str(lat), lon=str(lon), version="1")
    # Cut at boundary crossings, so disconnected inside portions are never bridged.
    virtual_id = -1
    for way in osmium.FileProcessor(str(path), osmium.osm.WAY):
        tags = way.tags
        if tags.get("highway") not in ROAD_TYPES or tags.get("area") == "yes":
            continue
        access = tags.get("motorcar", tags.get("motor_vehicle", tags.get("vehicle",tags.get("access"))))
        if access in {"no", "private"}:
            continue
        segments, run = [], []
        for ref in way.nodes:
            if ref.ref in nodes:
                run.append(ref.ref)
            else:
                if len(run) > 1:
                    segments.append(run)
                run = []
        if len(run) > 1:
            segments.append(run)
        for i, refs in enumerate(segments):
            wid = way.id if i == 0 else virtual_id
            if i:
                virtual_id -= 1
            el = ET.SubElement(xml, "way", id=str(wid), version="1")
            for ref in refs:
                ET.SubElement(el, "nd", ref=str(ref))
            for tag in tags:
                ET.SubElement(el, "tag", k=tag.k, v=tag.v)
    return xml


def build(path, output=CACHE):
    with TemporaryDirectory() as scratch:
        xml_path = Path(scratch) / "roads.osm"
        ET.ElementTree(read_roads(path)).write(xml_path, encoding="utf-8", xml_declaration=True)
        graph = ox.graph_from_xml(xml_path, simplify=True, retain_all=False)
    graph = clean_graph(ox.routing.add_edge_speeds(graph, hwy_speeds=SPEEDS, fallback=30))
    graph.graph.update(source="OpenStreetMap contributors via Geofabrik Pakistan",
                       source_file=Path(path).name, bbox_wsen=str(BBOX),
                       built_utc=datetime.now(timezone.utc).isoformat())
    save_graph(graph, output)
    return graph


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pbf", type=Path)
    parser.add_argument("--output", type=Path, default=CACHE)
    args = parser.parse_args()
    graph = build(args.pbf, args.output)
    print(f"{len(graph)} nodes, {graph.number_of_edges()} directed edges -> {args.output}")
