"""
Clinical Triage Environment — FastAPI Server

Exposes the environment as a REST API:
  POST /reset          → TriageObservation
  POST /step           → StepResult
  GET  /state          → EnvironmentState
  GET  /health         → 200 OK
  GET  /tasks          → list of available tasks
  GET  /docs           → OpenAPI docs (auto-generated)
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from clinical_triage.env import ClinicialTriageEnv
from clinical_triage.models import (
    EnvironmentState,
    StepResult,
    TriageAction,
    TriageObservation,
)

# ─────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────

app = FastAPI(
    title="Clinical Triage & Treatment Plan Agent Environment",
    description=(
        "An OpenEnv-compliant environment for training and evaluating AI agents "
        "on emergency department triage tasks. Three difficulty levels: "
        "easy (chief complaint), medium (vitals assessment), hard (differential diagnosis)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# Global environment state (single session)
# ─────────────────────────────────────────────

_env: Optional[ClinicialTriageEnv] = None


def get_env() -> ClinicialTriageEnv:
    global _env
    if _env is None:
        _env = ClinicialTriageEnv(task_name="chief_complaint_triage")
    return _env


# ─────────────────────────────────────────────
# Request / Response schemas
# ─────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_name: Optional[str] = None
    scenario_index: Optional[int] = None
    seed: Optional[int] = None


class StepRequest(BaseModel):
    esi_level: int
    complaint_category: str
    red_flags: list = []
    disposition: str
    primary_diagnosis: Optional[str] = None
    reasoning: str
    confidence: float


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────

@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok", "version": "1.0.0", "env": "clinical-triage-env"}


@app.get("/tasks")
async def list_tasks() -> Dict[str, Any]:
    return {
        "tasks": [
            {
                "name": "chief_complaint_triage",
                "difficulty": "easy",
                "max_steps": 2,
                "description": "Assign ESI level from chief complaint and basic vitals",
            },
            {
                "name": "vitals_assessment",
                "difficulty": "medium",
                "max_steps": 3,
                "description": "Interpret full vitals, identify red flags, determine disposition",
            },
            {
                "name": "differential_diagnosis",
                "difficulty": "hard",
                "max_steps": 4,
                "description": "Complex multi-system diagnosis with full clinical reasoning",
            },
        ]
    }


@app.post("/reset", response_model=TriageObservation)
async def reset(request: ResetRequest = ResetRequest()) -> TriageObservation:
    """
    Reset the environment and return the initial patient observation.
    Optionally specify task_name, scenario_index, and seed.
    """
    global _env
    task = request.task_name or "chief_complaint_triage"
    _env = ClinicialTriageEnv(
        task_name=task,
        scenario_index=request.scenario_index,
        seed=request.seed,
    )
    return _env.reset()


@app.post("/step", response_model=StepResult)
async def step(request: StepRequest) -> StepResult:
    """
    Submit a triage action. Returns next observation, reward, done flag, and breakdown.
    """
    env = get_env()
    try:
        action = TriageAction(
            esi_level=request.esi_level,
            complaint_category=request.complaint_category,
            red_flags=request.red_flags,
            disposition=request.disposition,
            primary_diagnosis=request.primary_diagnosis,
            reasoning=request.reasoning,
            confidence=request.confidence,
        )
        return env.step(action)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/state", response_model=EnvironmentState)
async def state() -> EnvironmentState:
    """Returns the current environment state without advancing the episode."""
    return get_env().state()


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("clinical_triage.server:app", host="0.0.0.0", port=port, reload=False)
