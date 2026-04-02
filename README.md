# Dynamic Agent Creator

Dynamic Agent Creator is a Python codebase for:
- turning a high-level goal into a task DAG,
- validating and scheduling task execution,
- running specialist agents with tool-use loops,
- persisting task artifacts in memory-backed storage.

This repository now includes a LangGraph runtime agent (`LangGraphRuntimeAgent`) in addition to the original runtime loop.

## Tech Stack

- Python 3.10+
- FastAPI (API layer)
- Pydantic v2 (schemas/config)
- NetworkX (DAG operations)
- LangGraph + LangChain Core (agent orchestration runtime)
- Pytest (tests)

## Installation

### Option A: editable install (recommended for development)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Option B: `requirements.txt`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the API

```bash
.venv/bin/python -m uvicorn api.main:app --reload --app-dir src --port 8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Goal decomposition example:

```bash
curl -X POST http://127.0.0.1:8000/plans/decompose \
  -H "Content-Type: application/json" \
  -d '{"goal_text":"Research topic X and write a short summary"}'
```

## High-Level Architecture

1. API accepts a goal (`api.main`).
2. Goal parser creates a structured plan (`planner.parser` + `planner.models`).
3. DAG integrity and topological generations are verified (`planner.dag`).
4. Scheduler/executor modules run tasks in dependency order (`engine.*`).
5. Agent instances execute each task using tools (`agents.*`, `tools.*`).
6. Observations/artifacts are written to blackboard/memory (`memory.*`).

## Code Flow (End-to-End)

### Flow A: Goal -> Plan API

1. `POST /plans/decompose` hits `api.main.decompose_goal`.
2. `GoalParser.parse(goal_text)` builds `Plan` + `Task` objects.
3. `assert_plan_is_dag(plan)` ensures no cycles and valid dependencies.
4. `topological_generations(plan)` computes executable layers.
5. `plan_to_response(plan)` serializes the plan to API response.

### Flow B: Task Execution (Runtime Agent)

1. `AgentFactory` builds an agent and tool registry.
2. Runtime receives a `Task` with required tool names.
3. Agent builds a system prompt from task + available tools.
4. Agent loop executes:
   - **Think**: produce next action intent
   - **Act**: call selected tool (with backoff)
   - **Observe**: store tool result as observation
   - **Reflect**: decide to continue/stop
5. On completion, artifact trace is saved to blackboard URI.

### Flow C: LangGraph Runtime (`LangGraphRuntimeAgent`)

1. A `StateGraph` is built with nodes: `think -> act -> observe -> reflect`.
2. Conditional edge from `reflect` routes to:
   - `END` when `done=True`
   - `think` when `done=False`
3. Final observations are persisted to blackboard as task artifact.

## File-by-File Responsibilities

### `src/api`

- `src/api/main.py`: FastAPI app, health endpoint, goal decomposition endpoint.
- `src/api/schemas.py`: API response/request schema models and converters.
- `src/api/__init__.py`: package exports.

### `src/planner`

- `src/planner/models.py`: core planning entities (`Plan`, `Task`, etc.).
- `src/planner/parser.py`: transforms natural language goal text into plan structure.
- `src/planner/dag.py`: DAG validation, cycle checks, topological grouping.
- `src/planner/__init__.py`: planner public imports.

### `src/engine`

- `src/engine/task_graph.py`: task graph construction/graph utilities for execution.
- `src/engine/scheduler.py`: schedule logic for dependency-aware execution order.
- `src/engine/executor.py`: task execution orchestration entrypoints.
- `src/engine/retry.py`: retry/backoff helpers.
- `src/engine/fsm.py`: finite-state behavior for task/agent progression.
- `src/engine/__init__.py`: engine package exports.

### `src/agents`

- `src/agents/base.py`: abstract base agent + observation model.
- `src/agents/config.py`: immutable runtime configuration for agents.
- `src/agents/runtime.py`: original runtime loop implementation.
- `src/agents/langgraph_runtime.py`: LangGraph-based runtime loop.
- `src/agents/__init__.py`: agent exports.

### `src/factory`

- `src/factory/agent_factory.py`: creates runtime agents, injects tools/blackboard.
- `src/factory/__init__.py`: factory package exports.

### `src/tools`

- `src/tools/base.py`: base tool interface + execution contract/backoff entrypoint.
- `src/tools/builtins.py`: built-in tool implementations (noop, web, doc, code, etc.).
- `src/tools/registry.py`: tool registration and lookup by name.
- `src/tools/__init__.py`: tool exports.

### `src/memory`

- `src/memory/base.py`: memory interface contracts.
- `src/memory/blackboard.py`: in-memory artifact store (`blackboard://...` URIs).
- `src/memory/short_term.py`: short-term state memory primitives.
- `src/memory/context_pruner.py`: trims observation context for token/runtime control.
- `src/memory/vector_store.py`: vector-store abstraction/stub for semantic retrieval.
- `src/memory/__init__.py`: memory exports.

### `src/eval`

- `src/eval/critic.py`: evaluation/critic logic for output quality checks.
- `src/eval/scoring.py`: scoring helpers/metrics.
- `src/eval/__init__.py`: eval exports.

### Tests

- `tests/test_planner_dag.py`: verifies DAG validation/topological behavior.
- `tests/test_context_pruner.py`: verifies context pruning behavior.

## LangGraph Usage Example

```python
import asyncio
from uuid import uuid4

from agents.config import AgentConfig
from factory.agent_factory import AgentFactory
from planner.models import Task


async def main() -> None:
    factory = AgentFactory()
    agent = factory.create_langgraph_runtime_agent(
        AgentConfig(name="langgraph-worker", model_provider="stub")
    )
    task = Task(
        id=uuid4(),
        title="Draft summary",
        description="Generate a short summary for the input document.",
        required_tool_names=["document_write"],
    )
    await agent.run_task(task)
    print("artifact:", task.artifact_uri)


asyncio.run(main())
```

## Development Commands

Run tests:

```bash
.venv/bin/python -m pytest -q
```

Run lints:

```bash
.venv/bin/ruff check src tests
```
