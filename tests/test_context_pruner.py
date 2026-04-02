"""Context pruner tests."""

from __future__ import annotations

import pytest

from agents.base import AgentObservation
from memory import ContextPruner, PrunerConfig


@pytest.mark.asyncio
async def test_pruner_collapses_old_observations() -> None:
    cfg = PrunerConfig(max_observations=4, summarize_trigger=3)
    pruner = ContextPruner(cfg)
    obs = [
        AgentObservation(source="t1", content="a" * 50),
        AgentObservation(source="t2", content="b" * 50),
        AgentObservation(source="t3", content="c" * 50),
        AgentObservation(source="t4", content="d" * 50),
    ]
    out = await pruner.prune(obs)
    assert len(out) <= cfg.max_observations
    assert any(o.source == "context_pruner" for o in out)
