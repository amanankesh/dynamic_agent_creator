"""DAG construction and validation using NetworkX."""

from __future__ import annotations

from uuid import UUID

import networkx as nx

from planner.models import Plan


def plan_to_digraph(plan: Plan) -> nx.DiGraph:
    """Build a directed graph: edge (dep -> task) means task depends on dep."""
    g: nx.DiGraph = nx.DiGraph()
    ids = {t.id for t in plan.tasks}
    for t in plan.tasks:
        g.add_node(t.id, task_ref=t.id)
        for dep in t.dependencies:
            if dep not in ids:
                raise ValueError(f"Task {t.id} depends on unknown task id {dep}")
            g.add_edge(dep, t.id)
    return g


def assert_plan_is_dag(plan: Plan) -> nx.DiGraph:
    """
    Validate that the plan graph is acyclic. Call before execution.
    Raises ValueError if cycles exist or structure is invalid.
    """
    g = plan_to_digraph(plan)
    if not nx.is_directed_acyclic_graph(g):
        cycles = list(nx.simple_cycles(g))
        raise ValueError(f"Plan is not a DAG; cycles found: {cycles[:3]}")
    return g


def topological_generations(plan: Plan) -> list[list[UUID]]:
    """
    Layers of tasks that can run in parallel within each layer (same generation).
    """
    g = assert_plan_is_dag(plan)
    generations: list[list[UUID]] = []
    for gen in nx.topological_generations(g):
        generations.append(list(gen))
    return generations


def dependents_map(plan: Plan) -> dict[UUID, frozenset[UUID]]:
    """Map task_id -> direct dependents (tasks that list this id in dependencies)."""
    g = plan_to_digraph(plan)
    return {n: frozenset(g.successors(n)) for n in g.nodes}


def ancestors(plan: Plan, task_id: UUID) -> frozenset[UUID]:
    g = plan_to_digraph(plan)
    return frozenset(nx.ancestors(g, task_id))


def descendants(plan: Plan, task_id: UUID) -> frozenset[UUID]:
    g = plan_to_digraph(plan)
    return frozenset(nx.descendants(g, task_id))


def subgraph_reset_nodes(plan: Plan, failed_task_id: UUID) -> frozenset[UUID]:
    """Node and all its descendants (for critic rollback)."""
    desc = descendants(plan, failed_task_id)
    return frozenset({failed_task_id}) | desc
