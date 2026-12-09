"""Deterministic graph-class predicates for CLASS_* DSL tokens."""

from __future__ import annotations

import networkx as nx


def is_connected_valid(G: nx.Graph) -> bool:
    """CLASS_CONN: simple, undirected, loopless, connected graph with n >= 3."""
    return (
        not G.is_directed()
        and nx.number_of_selfloops(G) == 0
        and G.number_of_nodes() >= 3
        and nx.is_connected(G)
    )


def is_tree(G: nx.Graph) -> bool:
    """CLASS_TREE: connected graph with m == n - 1."""
    return is_connected_valid(G) and G.number_of_edges() == G.number_of_nodes() - 1


def is_bipartite(G: nx.Graph) -> bool:
    """CLASS_BIP: connected bipartite graph."""
    return is_connected_valid(G) and nx.is_bipartite(G)


def is_regular(G: nx.Graph) -> bool:
    """CLASS_REG: connected regular graph (d_min == d_max)."""
    if not is_connected_valid(G):
        return False
    degs = [d for _, d in G.degree()]
    return min(degs) == max(degs)


def is_cubic(G: nx.Graph) -> bool:
    """CLASS_CUBIC: connected 3-regular graph."""
    if not is_connected_valid(G):
        return False
    return all(d == 3 for _, d in G.degree())


def is_triangle_free(G: nx.Graph) -> bool:
    """CLASS_TRIFREE: connected graph with 0 triangles."""
    if not is_connected_valid(G):
        return False
    return sum(nx.triangles(G).values()) == 0


def is_claw_free(G: nx.Graph) -> bool:
    """CLASS_CLAWFREE: connected graph with no induced K_{1,3}."""
    if not is_connected_valid(G):
        return False
    for v in G.nodes():
        nbrs = list(G.neighbors(v))
        k = len(nbrs)
        if k < 3:
            continue
        # Check if any 3 neighbors form an independent set
        for i in range(k):
            u1 = nbrs[i]
            for j in range(i + 1, k):
                u2 = nbrs[j]
                if G.has_edge(u1, u2):
                    continue
                for m in range(j + 1, k):
                    u3 = nbrs[m]
                    if not G.has_edge(u1, u3) and not G.has_edge(u2, u3):
                        return False
    return True


def is_planar(G: nx.Graph) -> bool:
    """CLASS_PLANAR: connected planar graph."""
    if not is_connected_valid(G):
        return False
    planar, _ = nx.check_planarity(G)
    return bool(planar)


PREDICATES = {
    "CLASS_CONN": is_connected_valid,
    "CLASS_TREE": is_tree,
    "CLASS_BIP": is_bipartite,
    "CLASS_REG": is_regular,
    "CLASS_CUBIC": is_cubic,
    "CLASS_TRIFREE": is_triangle_free,
    "CLASS_CLAWFREE": is_claw_free,
    "CLASS_PLANAR": is_planar,
}


def check_predicate(G: nx.Graph, graph_class: str) -> bool:
    """Check whether G satisfies the given CLASS_* predicate."""
    fn = PREDICATES.get(graph_class)
    if fn is None:
        raise ValueError(f"Unknown graph class predicate: {graph_class!r}")
    return fn(G)
