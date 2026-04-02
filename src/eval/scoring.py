"""Scoring helpers for critic / quality gates."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class TaskScore(BaseModel):
    model_config = {"frozen": True}

    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str = ""


def stub_score_task_output(payload: dict[str, Any]) -> TaskScore:
    """Placeholder: always pass if stub agent wrote an artifact pointer."""
    ok = bool(payload.get("artifact_uri") or payload.get("observations"))
    return TaskScore(passed=ok, score=1.0 if ok else 0.0, reason="stub")
