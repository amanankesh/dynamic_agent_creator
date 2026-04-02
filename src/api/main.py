"""FastAPI entrypoint (MVP)."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from api.schemas import PlanResponse, plan_to_response
from planner import GoalParser, assert_plan_is_dag, topological_generations

app = FastAPI(title="Dynamic Agent Creator", version="0.1.0")
_parser = GoalParser()


class DecomposeRequest(BaseModel):
    goal_text: str = Field(..., min_length=1)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/plans/decompose", response_model=PlanResponse)
async def decompose_goal(body: DecomposeRequest) -> PlanResponse:
    try:
        plan = _parser.parse(body.goal_text)
        assert_plan_is_dag(plan)
        _ = topological_generations(plan)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return plan_to_response(plan)
