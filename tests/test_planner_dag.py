"""Planner and DAG engine tests."""

from __future__ import annotations

import networkx as nx
import pytest

from engine import DAGScheduler, TaskGraphEngine, execute_task_with_agent
from factory import AgentFactory
from planner import GoalParser, assert_plan_is_dag, topological_generations


def test_lip_sync_goal_is_dag_with_at_least_four_dependency_edges() -> None:
    parser = GoalParser()
    plan = parser.parse("Build a lip-sync model")
    g = assert_plan_is_dag(plan)
    assert nx.is_directed_acyclic_graph(g)
    assert plan.dependency_count() >= 4
    assert len(plan.tasks) >= 4
    gens = topological_generations(plan)
    assert len(gens) >= 2


@pytest.mark.asyncio
async def test_scheduler_runs_all_tasks_stub_agent() -> None:
    parser = GoalParser()
    plan = parser.parse("Build a lip-sync model")
    factory = AgentFactory()
    agent = factory.create_runtime_agent()

    engine = TaskGraphEngine(plan)

    async def runner(t) -> None:
        await execute_task_with_agent(t, agent, max_attempts=2)

    sched = DAGScheduler(engine, runner)
    await sched.run_to_completion()
    for t in plan.tasks:
        assert t.state.value == "COMPLETED"


@pytest.mark.asyncio
async def test_critic_rollback_resets_subgraph() -> None:
    from agents import AgentConfig
    from eval import CriticAgent
    from planner.models import TaskState

    parser = GoalParser()
    plan = parser.parse("Build a lip-sync model")
    engine = TaskGraphEngine(plan)
    for t in plan.tasks:
        t.state = TaskState.COMPLETED

    critic = CriticAgent(AgentConfig(name="critic", model_provider="stub"), engine)
    training = next(t for t in plan.tasks if t.title.startswith("Train"))
    verdict = await critic.evaluate_and_maybe_rollback(training, payload={})
    assert verdict.passed is False
    assert training.id in verdict.rollback_nodes
    for tid in verdict.rollback_nodes:
        assert engine.task(tid).state.value == "PENDING"

    research = next(t for t in plan.tasks if "Research" in t.title)
    assert research.state == TaskState.COMPLETED
