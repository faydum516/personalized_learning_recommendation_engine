from __future__ import annotations

import networkx as nx


def build_prerequisite_dag(course_ids: set[str], edges: list[tuple[str, str]]) -> nx.DiGraph:
    g = nx.DiGraph()
    for cid in course_ids:
        g.add_node(cid)
    for pre, dep in edges:
        if pre in course_ids and dep in course_ids:
            g.add_edge(pre, dep)
    if not nx.is_directed_acyclic_graph(g):
        raise ValueError("Prerequisite edges must form a DAG")
    return g


def completed_course_ids(ratings_row: dict[str, float], min_rating: float = 3.0) -> set[str]:
    return {cid for cid, r in ratings_row.items() if r is not None and r >= min_rating}


def feasible_next_courses(course_ids: set[str], edges: list[tuple[str, str]], completed: set[str]) -> set[str]:
    g = build_prerequisite_dag(course_ids, edges)
    feasible: set[str] = set()
    for cid in course_ids:
        if cid in completed:
            continue
        preds = set(g.predecessors(cid))
        if preds <= completed:
            feasible.add(cid)
    return feasible


def missing_prereqs(cid: str, course_ids: set[str], edges: list[tuple[str, str]], completed: set[str]) -> list[str]:
    g = build_prerequisite_dag(course_ids, edges)
    preds = list(g.predecessors(cid))
    return [p for p in preds if p not in completed]
