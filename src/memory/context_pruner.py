"""Summarize or drop old observations to bound context size (token optimization)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from pydantic import BaseModel, Field

from agents.base import AgentObservation


class PrunerConfig(BaseModel):
    model_config = {"frozen": True}

    max_observations: int = Field(default=12, ge=1, le=256)
    summarize_trigger: int = Field(default=8, ge=2)
    summary_max_chars: int = Field(default=1200, ge=100)


class ContextPruner:
    """
    When observations exceed the soft threshold, collapse older entries into one summary blob.
    Production: call an LLM summarizer via `summarize_fn`.
    """

    def __init__(
        self,
        config: PrunerConfig | None = None,
        summarize_fn: Callable[[list[AgentObservation]], Awaitable[str]] | None = None,
    ) -> None:
        self._config = config or PrunerConfig()
        self._summarize_fn = summarize_fn

    async def prune(self, observations: list[AgentObservation]) -> list[AgentObservation]:
        if len(observations) <= self._config.summarize_trigger:
            return observations[-self._config.max_observations :]

        keep = observations[-(self._config.max_observations - 1) :]
        older = observations[: -len(keep)]
        if self._summarize_fn is not None:
            summary_text = await self._summarize_fn(older)
        else:
            summary_text = self._stub_summary(older)
        summary_text = summary_text[: self._config.summary_max_chars]
        summary_obs = AgentObservation(
            source="context_pruner",
            content=summary_text,
            metadata={"pruned_count": len(older)},
        )
        return [summary_obs] + keep

    def _stub_summary(self, older: list[AgentObservation]) -> str:
        parts = [f"{o.source}: {o.content[:200]}" for o in older]
        return "Summary of prior observations:\n" + "\n".join(parts)
