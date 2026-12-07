"""Small test of the road and ferry graph: Greece, Bulgaria and Turkey, from OpenStreetMap. Geometry only; no outcomes.

Roads are treated as two-way: one-way stretches near ports otherwise cut places off in one direction, and hours, not lane direction, are what's measured.
Checks whether extracts join at the borders, whether ferries connect islands, and whether travel times are plausible. Speeds are fixed by road class; ferries use
OSM's duration tag where present, otherwise a fixed speed. Motorway, trunk and primary roads with their links, and ferry ways, are kept. Ferries end on port roads that aren't
kept, so each ferry end is joined to the nearest kept road within LINK_KM. Points are snapped within the largest component, and the snap distance is printed because a long one means a place is cut off.

Usage: python code/18_network_test_graph.py <dir with *.osm.pbf> <out csv>   (needs osmium, numpy, scipy)
"""
import csv
import math
import pathlib
import re
import sys

import numpy as np
import osmium
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

KMH = {"motorway": 100, "motorway_link": 50, "trunk": 80, "trunk_link": 40, "primary": 65, "primary_link": 35}
FERRY_KMH = 30
LINK_KM = 15
LINK_KMH = 30
POINTS = {"Kapitan Andreevo": (41.72, 26.32), "Kipoi": (40.92, 26.33), "Istanbul": (41.04, 28.98), "Sofia": (42.70, 23.32), "Plovdiv": (42.15, 24.75), "Athens": (37.98, 23.73),
          "Thessaloniki": (40.64, 22.94), "Patras": (38.25, 21.73), "Volos": (39.36, 22.94), "Heraklion": (35.34, 25.13), "Piraeus": (37.94, 23.64), "Rhodes": (36.44, 28.22)}


def hav(a, b):
    p = math.pi / 180
    h = math.sin((b[0] - a[0]) * p / 2) ** 2 + math.cos(a[0] * p) * math.cos(b[0] * p) * math.sin((b[1] - a[1]) * p / 2) ** 2
    return 12742 * math.asin(h ** 0.5)


def duration(tag):
    m = re.fullmatch(r"(\d+):(\d+)(?::\d+)?", tag or "")
    if m:
        return int(m.group(1)) + int(m.group(2)) / 60
    return float(tag) / 60 if re.fullmatch(r"\d+(\.\d+)?", tag or "") else None


class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.edges = {}
        self.nodes = {}
        self.ferries = self.ferry_timed = 0
        self.ferry_ends = set()
        self.road_nodes = set()

    def way(self, w):
        hw, rt = w.tags.get("highway"), w.tags.get("route")
        ferry = rt == "ferry" and w.tags.get("motor_vehicle", "") != "no"
        if hw not in KMH and not ferry:
            return
        pts = []
        for n in w.nodes:
            if not n.location.valid():
                continue
            pts.append((n.ref, (n.location.lat, n.location.lon)))
        if len(pts) < 2:
            return
        for r, ll in pts:
            self.nodes[r] = ll
        L = [hav(pts[i][1], pts[i + 1][1]) for i in range(len(pts) - 1)]
        if ferry:
            self.ferry_ends.update((pts[0][0], pts[-1][0]))
            self.ferries += 1
            d = duration(w.tags.get("duration"))
            self.ferry_timed += d is not None
            total = sum(L) or 1
            hours = [(d * x / total if d else x / FERRY_KMH) for x in L]
        else:
            self.road_nodes.update(r for r, _ in pts)
            hours = [x / KMH[hw] for x in L]
        for i, h in enumerate(hours):
            key = (pts[i][0], pts[i + 1][0])
            self.edges[key] = min(h, self.edges.get(key, 1e9))
            key = (pts[i + 1][0], pts[i][0])
            self.edges[key] = min(h, self.edges.get(key, 1e9))


def main(folder, out):
    h = H()
    for f in sorted(pathlib.Path(folder).glob("*.osm.pbf")):
        before = len(h.edges)
        h.apply_file(str(f), locations=True)
        print(f.name, "added", len(h.edges) - before, "directed edges; ferries so far", h.ferries, "with duration", h.ferry_timed, flush=True)
    roads = sorted(h.road_nodes)
    xyz = lambda r: (h.nodes[r][0] * 111.0, h.nodes[r][1] * 111.0 * math.cos(h.nodes[r][0] * math.pi / 180))
    tree = cKDTree([xyz(r) for r in roads])
    linked = far = 0
    for e in h.ferry_ends:
        if e in h.road_nodes:
            continue
        d, k = tree.query(xyz(e))
        if d <= LINK_KM:
            linked += 1
            for key in ((e, roads[k]), (roads[k], e)):
                h.edges[key] = min(d / LINK_KMH, h.edges.get(key, 1e9))
        else:
            far += 1
    print(len(h.ferry_ends), "ferry ends;", linked, "joined to a road;", far, "with no road within", LINK_KM, "km")
    ids = {r: i for i, r in enumerate(h.nodes)}
    ij = np.array([(ids[a], ids[b]) for a, b in h.edges])
    G = coo_matrix((np.fromiter(h.edges.values(), float), (ij[:, 0], ij[:, 1])), shape=(len(ids), len(ids))).tocsr()
    n, lab = connected_components(G, directed=False)
    size = np.bincount(lab)
    main_c = size.argmax()
    print(len(ids), "nodes;", G.nnz, "edges;", n, "components; largest holds", round(size[main_c] / len(ids), 4))
    keep = np.where(lab == main_c)[0]
    ll = np.array([h.nodes[r] for r in h.nodes])
    idx = {}
    for name, p in POINTS.items():
        c = np.cos(p[0] * math.pi / 180)
        d = ((ll[keep, 0] - p[0]) ** 2 + (c * (ll[keep, 1] - p[1])) ** 2)
        k = keep[d.argmin()]
        idx[name] = k
        print(f"  {name}: snapped {111 * d.min() ** 0.5:.1f} km from its point")
    names = list(POINTS)
    T = dijkstra(G, indices=[idx[x] for x in names])
    rows = [(a, b, round(float(T[i, idx[b]]), 2), round(hav(POINTS[a], POINTS[b]))) for i, a in enumerate(names) for b in names if a < b]
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("from to hours straight_km".split())
        w.writerows(rows)
    for a, b, t, k in rows:
        if a in ("Athens", "Istanbul", "Kapitan Andreevo", "Kipoi", "Heraklion", "Piraeus", "Sofia") and b in ("Thessaloniki", "Sofia", "Kapitan Andreevo", "Kipoi", "Patras", "Heraklion", "Rhodes", "Piraeus", "Volos", "Istanbul", "Plovdiv"):
            print(f"  {a} to {b}: {t} h, {k} km straight")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
