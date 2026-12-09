"""Named spectral/extremal graph matcher with House of Graphs metadata."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import networkx as nx


@dataclass(frozen=True)
class NamedGraphMatch:
    """Metadata for a recognized canonical graph."""

    name: str
    hog_id: str
    description: str
    graph6: str


def _build_clebsch_graph() -> nx.Graph:
    """16-vertex 5-regular Clebsch graph (folded 5-cube)."""
    G = nx.Graph()
    G.add_nodes_from(range(16))
    for u in range(16):
        for v in range(u + 1, 16):
            hd = (u ^ v).bit_count()
            if hd in (1, 4):
                G.add_edge(u, v)
    return G


def _build_shrikhande_graph() -> nx.Graph:
    """16-vertex 6-regular Shrikhande graph on Z_4 x Z_4."""
    G = nx.Graph()
    diffs = {(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)}
    nodes = [(i, j) for i in range(4) for j in range(4)]
    G.add_nodes_from(range(16))
    for idx1, (i1, j1) in enumerate(nodes):
        for idx2 in range(idx1 + 1, 16):
            i2, j2 = nodes[idx2]
            if ((i1 - i2) % 4, (j1 - j2) % 4) in diffs:
                G.add_edge(idx1, idx2)
    return G


def _build_hoffman_singleton_graph() -> nx.Graph:
    """50-vertex 7-regular Hoffman-Singleton graph via Robertson pentagon-pentagram construction."""
    G = nx.Graph()
    G.add_nodes_from(range(50))
    # P_{h, i}: 0..24 (5 pentagons), Q_{j, k}: 25..49 (5 pentagrams)
    for h in range(5):
        for i in range(5):
            u = 5 * h + i
            v = 5 * h + ((i + 1) % 5)
            G.add_edge(u, v)
    for j in range(5):
        for k in range(5):
            u = 25 + 5 * j + k
            v = 25 + 5 * j + ((k + 2) % 5)
            G.add_edge(u, v)
    for h in range(5):
        for i in range(5):
            for j in range(5):
                k = (h * j + i) % 5
                G.add_edge(5 * h + i, 25 + 5 * j + k)
    return G


@lru_cache(maxsize=1)
def _get_catalog() -> list[tuple[str, str, str, nx.Graph, tuple[int, int, tuple[int, ...]], str]]:
    entries: list[tuple[str, str, str, nx.Graph]] = [
        ("K_4", "HoG:192", "Complete graph on 4 vertices", nx.complete_graph(4)),
        ("K_5", "HoG:206", "Complete graph on 5 vertices", nx.complete_graph(5)),
        ("K_{3,3}", "HoG:182", "Complete bipartite utility graph", nx.complete_bipartite_graph(3, 3)),
        ("C_6", "HoG:108", "6-vertex cycle graph", nx.cycle_graph(6)),
        ("Cubical", "HoG:156", "3-cube graph Q_3", nx.cubical_graph()),
        ("Petersen", "HoG:660", "10-vertex 3-regular cage (girth 5)", nx.petersen_graph()),
        ("Heawood", "HoG:642", "14-vertex 3-regular (3,6)-cage", nx.heawood_graph()),
        ("McGee", "HoG:1258", "24-vertex 3-regular (3,7)-cage", nx.LCF_graph(24, [12, 7, -7], 8)),
        ("Clebsch", "HoG:694", "16-vertex 5-regular triangle-free srg(16,5,0,2)", _build_clebsch_graph()),
        ("Shrikhande", "HoG:1254", "16-vertex 6-regular srg(16,6,2,2)", _build_shrikhande_graph()),
        ("Paley(5)", "HoG:78", "5-vertex self-complementary Paley graph C_5", nx.paley_graph(5)),
        ("Paley(9)", "HoG:498", "9-vertex 4-regular Paley graph", nx.paley_graph(9)),
        ("Paley(13)", "HoG:1318", "13-vertex 6-regular Paley graph", nx.paley_graph(13)),
        ("Paley(17)", "HoG:2850", "17-vertex 8-regular Paley graph", nx.paley_graph(17)),
        ("Hoffman-Singleton", "HoG:1264", "50-vertex 7-regular Moore graph srg(50,7,0,1)", _build_hoffman_singleton_graph()),
        ("Dodecahedral", "HoG:1244", "20-vertex 3-regular Platonic graph", nx.dodecahedral_graph()),
        ("Icosahedral", "HoG:1246", "12-vertex 5-regular Platonic graph", nx.icosahedral_graph()),
    ]
    out = []
    for name, hog_id, desc, g in entries:
        g_undir = nx.Graph(g)
        sig = (
            g_undir.number_of_nodes(),
            g_undir.number_of_edges(),
            tuple(sorted(d for _, d in g_undir.degree())),
        )
        g6 = nx.to_graph6_bytes(g_undir, header=False).decode("ascii").strip()
        out.append((name, hog_id, desc, g_undir, sig, g6))
    return out


def identify_named_graph(graph_or_g6: nx.Graph | str) -> NamedGraphMatch | None:
    """Identify a graph (or canonical graph6 string) against famous spectral/extremal graphs."""
    if isinstance(graph_or_g6, str):
        g = nx.from_graph6_bytes(graph_or_g6.strip().encode("ascii"))
    elif graph_or_g6.is_directed():
        g = graph_or_g6.to_undirected()
    else:
        g = graph_or_g6

    sig = (
        g.number_of_nodes(),
        g.number_of_edges(),
        tuple(sorted(d for _, d in g.degree())),
    )
    g6 = nx.to_graph6_bytes(g, header=False).decode("ascii").strip()

    for name, hog_id, desc, ref_g, ref_sig, ref_g6 in _get_catalog():
        if sig != ref_sig:
            continue
        if g6 == ref_g6 or nx.is_isomorphic(g, ref_g):
            return NamedGraphMatch(name=name, hog_id=hog_id, description=desc, graph6=g6)
    return None
