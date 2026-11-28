"""Classical graph search algorithms (BFS, DFS, Dijkstra, A*) over UMKM ecosystem graph."""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from umkm_post_training.data.schema import coerce_umkm_numeric, normalize_placeholders


@dataclass(frozen=True)
class GraphSearchResult:
    algorithm: str
    start_node: str
    goal_node: str
    found: bool
    path: list[str]
    total_cost: float
    nodes_expanded: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_umkm_ecosystem_graph(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Build weighted directed UMKM ecosystem transition graph from real records.

    Layers: Start('UMKM_Start') -> Sector('sector:<name>') -> Channel('channel:<marketplace>')
    -> Legal('legal:<status>') -> Outcome('outcome:High_Success' | 'outcome:Needs_Improvement').
    Edge weights reflect empirical financial friction (1.0 - success_rate + epsilon).
    """
    clean_df, _ = normalize_placeholders(df)
    num_df = coerce_umkm_numeric(clean_df).dropna(subset=["jenis_usaha", "marketplace", "status_legalitas", "omset", "laba"]).copy()
    num_df["is_healthy"] = ((num_df["laba"] > 0) & (num_df["omset"] > 0)).astype(float)

    adj: dict[str, dict[str, float]] = {"UMKM_Start": {}}

    def _add_edge(u: str, v: str, weight: float) -> None:
        adj.setdefault(u, {})
        adj.setdefault(v, {})
        adj[u][v] = round(max(0.05, float(weight)), 4)

    # Layer 1: Start -> Sector
    for sector, grp in num_df.groupby("jenis_usaha", observed=True):
        s_node = f"sector:{sector}"
        sr = float(grp["is_healthy"].mean())
        _add_edge("UMKM_Start", s_node, 1.1 - sr)

        # Layer 2: Sector -> Marketplace
        for mkt, m_grp in grp.groupby("marketplace", observed=True):
            m_node = f"channel:{mkt}"
            m_sr = float(m_grp["is_healthy"].mean())
            _add_edge(s_node, m_node, 1.15 - m_sr)

    # Layer 3: Marketplace -> Legal status
    for mkt, grp in num_df.groupby("marketplace", observed=True):
        m_node = f"channel:{mkt}"
        for leg, l_grp in grp.groupby("status_legalitas", observed=True):
            l_node = f"legal:{leg}"
            l_sr = float(l_grp["is_healthy"].mean())
            _add_edge(m_node, l_node, 1.15 - l_sr)

    # Layer 4: Legal status -> Outcome
    for leg, grp in num_df.groupby("status_legalitas", observed=True):
        l_node = f"legal:{leg}"
        sr = float(grp["is_healthy"].mean())
        _add_edge(l_node, "outcome:High_Success", 1.1 - sr)
        _add_edge(l_node, "outcome:Needs_Improvement", 0.5 + sr)

    return adj


def _path_cost(graph: dict[str, dict[str, float]], path: list[str]) -> float:
    return round(sum(graph[u][v] for u, v in zip(path, path[1:])), 4)


def search_bfs(graph: dict[str, dict[str, float]], start: str, goal: str) -> GraphSearchResult:
    """Unweighted Breadth-First Search returning fewest-hop path."""
    if start not in graph or goal not in graph:
        return GraphSearchResult("BFS", start, goal, False, [], float("inf"), 0)

    queue: deque[list[str]] = deque([[start]])
    visited = {start}
    expanded = 0

    while queue:
        path = queue.popleft()
        node = path[-1]
        expanded += 1
        if node == goal:
            return GraphSearchResult("BFS", start, goal, True, path, _path_cost(graph, path), expanded)
        for nxt in sorted(graph.get(node, {})):
            if nxt not in visited:
                visited.add(nxt)
                queue.append([*path, nxt])

    return GraphSearchResult("BFS", start, goal, False, [], float("inf"), expanded)


def search_dfs(graph: dict[str, dict[str, float]], start: str, goal: str) -> GraphSearchResult:
    """Depth-First Search returning first discovered path."""
    if start not in graph or goal not in graph:
        return GraphSearchResult("DFS", start, goal, False, [], float("inf"), 0)

    stack: list[list[str]] = [[start]]
    visited: set[str] = set()
    expanded = 0

    while stack:
        path = stack.pop()
        node = path[-1]
        if node in visited:
            continue
        visited.add(node)
        expanded += 1
        if node == goal:
            return GraphSearchResult("DFS", start, goal, True, path, _path_cost(graph, path), expanded)
        for nxt in sorted(graph.get(node, {}), reverse=True):
            if nxt not in visited:
                stack.append([*path, nxt])

    return GraphSearchResult("DFS", start, goal, False, [], float("inf"), expanded)


def search_dijkstra(graph: dict[str, dict[str, float]], start: str, goal: str) -> GraphSearchResult:
    """Dijkstra shortest-cost path over weighted UMKM ecosystem graph."""
    if start not in graph or goal not in graph:
        return GraphSearchResult("Dijkstra", start, goal, False, [], float("inf"), 0)

    heap: list[tuple[float, str, list[str]]] = [(0.0, start, [start])]
    best_dist: dict[str, float] = {start: 0.0}
    expanded = 0

    while heap:
        cost, node, path = heapq.heappop(heap)
        if cost > best_dist.get(node, float("inf")):
            continue
        expanded += 1
        if node == goal:
            return GraphSearchResult("Dijkstra", start, goal, True, path, round(cost, 4), expanded)
        for nxt, w in graph.get(node, {}).items():
            new_cost = cost + w
            if new_cost < best_dist.get(nxt, float("inf")):
                best_dist[nxt] = new_cost
                heapq.heappush(heap, (new_cost, nxt, [*path, nxt]))

    return GraphSearchResult("Dijkstra", start, goal, False, [], float("inf"), expanded)


def _layer_heuristic(node: str) -> float:
    """Admissible lower-bound heuristic estimating remaining hops x minimum edge cost (0.05)."""
    if node == "UMKM_Start":
        return 0.20
    if node.startswith("sector:"):
        return 0.15
    if node.startswith("channel:"):
        return 0.10
    if node.startswith("legal:"):
        return 0.05
    return 0.0


def search_astar(graph: dict[str, dict[str, float]], start: str, goal: str) -> GraphSearchResult:
    """A* informed shortest-path search using admissible layer lower-bound heuristic."""
    if start not in graph or goal not in graph:
        return GraphSearchResult("A*", start, goal, False, [], float("inf"), 0)

    heap: list[tuple[float, float, str, list[str]]] = [(_layer_heuristic(start), 0.0, start, [start])]
    best_g: dict[str, float] = {start: 0.0}
    expanded = 0

    while heap:
        _, g_cost, node, path = heapq.heappop(heap)
        if g_cost > best_g.get(node, float("inf")):
            continue
        expanded += 1
        if node == goal:
            return GraphSearchResult("A*", start, goal, True, path, round(g_cost, 4), expanded)
        for nxt, w in graph.get(node, {}).items():
            new_g = g_cost + w
            if new_g < best_g.get(nxt, float("inf")):
                best_g[nxt] = new_g
                f_cost = new_g + _layer_heuristic(nxt)
                heapq.heappush(heap, (f_cost, new_g, nxt, [*path, nxt]))

    return GraphSearchResult("A*", start, goal, False, [], float("inf"), expanded)


def run_all_graph_searches(
    df: pd.DataFrame,
    start: str = "UMKM_Start",
    goal: str = "outcome:High_Success",
) -> dict[str, Any]:
    """Build UMKM ecosystem graph and compare BFS, DFS, Dijkstra, and A*."""
    graph = build_umkm_ecosystem_graph(df)
    results = [
        search_bfs(graph, start, goal).to_dict(),
        search_dfs(graph, start, goal).to_dict(),
        search_dijkstra(graph, start, goal).to_dict(),
        search_astar(graph, start, goal).to_dict(),
    ]
    edge_count = sum(len(neighbors) for neighbors in graph.values())
    return {
        "node_count": len(graph),
        "edge_count": edge_count,
        "graph": graph,
        "searches": results,
    }
