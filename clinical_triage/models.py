"""
Clinical Triage Environment — Pydantic Models
All typed models for Observation, Action, Reward, and State.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
# Sub-models
# ─────────────────────────────────────────────

class Vitals(BaseModel):
    heart_rate: Optional[int] = Field(None, description="Heart rate in bpm")
    systolic_bp: Optional[int] = Field(None, description="Systolic blood pressure mmHg")
    diastolic_bp: Optional[int] = Field(None, description="Diastolic blood pressure mmHg")
    respiratory_rate: Optional[int] = Field(None, description="Breaths per minute")
    spo2: Optional[float] = Field(None, description="Oxygen saturation %")
    temperature_c: Optional[float] = Field(None, description="Temperature in Celsius")
    gcs: Optional[int] = Field(None, description="Glasgow Coma Scale 3–15")
    pain_score: Optional[int] = Field(None, description="Pain score 0–10")


class PatientInfo(BaseModel):
    age: int
    gender: str
    weight_kg: Optional[float] = None


class MedicalHistory(BaseModel):
    conditions: List[str] = Field(default_factory=list)
    medications: List[str] = Field(default_factory=list)
    allergies: List[str] = Field(default_factory=list)


# ─────────────────────────────────────────────
# OpenEnv: Observation
# ─────────────────────────────────────────────

class TriageObservation(BaseModel):
    """The observation returned to the agent at each step."""

    patient_id: str
    task_name: str
    task_description: str
    step_number: int
    max_steps: int

    # Clinical data
    patient_info: PatientInfo
    chief_complaint: str
    vitals: Vitals
    symptoms: List[str]
    history: MedicalHistory

    # Additional context revealed progressively per step
    additional_info: Optional[str] = Field(
        None, description="Extra clinical info revealed at this step (labs, imaging, etc.)"
    )
    feedback: Optional[str] = Field(
        None, description="Feedback from previous step's triage decision"
    )

    # Instructions
    action_instructions: str = Field(
        default=(
            "Provide a TriageAction with: esi_level (1-5), complaint_category, "
            "red_flags (list), disposition, primary_diagnosis, reasoning, confidence."
        )
    )


# ─────────────────────────────────────────────
# OpenEnv: Action
# ─────────────────────────────────────────────

VALID_DISPOSITIONS = {
    "resuscitation",
    "ed_immediate",
    "ed_standard",
    "urgent_care",
    "primary_care",
    "discharge",
}

VALID_CATEGORIES = {
    "cardiac",
    "respiratory",
    "neurological",
    "trauma",
    "gi",
    "infectious",
    "psychiatric",
    "toxicological",
    "obstetric",
    "other",
}


class TriageAction(BaseModel):
    """The action submitted by the agent at each step."""

    esi_level: int = Field(
        ..., ge=1, le=5,
        description="ESI level 1 (most urgent) to 5 (least urgent)"
    )
    complaint_category: str = Field(
        ...,
        description=(
            "Category: cardiac | respiratory | neurological | trauma | gi | "
            "infectious | psychiatric | toxicological | obstetric | other"
        )
    )
    red_flags: List[str] = Field(
        default_factory=list,
        description="List of identified red-flag symptoms/signs"
    )
    disposition: str = Field(
        ...,
        description=(
            "Disposition: resuscitation | ed_immediate | ed_standard | "
            "urgent_care | primary_care | discharge"
        )
    )
    primary_diagnosis: Optional[str] = Field(
        None,
        description="Primary suspected diagnosis (required for medium/hard tasks)"
    )
    reasoning: str = Field(
        ..., min_length=10,
        description="Clinical reasoning behind this triage decision"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0,
        description="Agent's confidence in this decision (0.0–1.0)"
    )


# ─────────────────────────────────────────────
# OpenEnv: Reward
# ─────────────────────────────────────────────

class TriageReward(BaseModel):
    """Decomposed reward returned after each step."""

    total: float = Field(..., ge=0.0, le=1.0, description="Overall step reward")

    # Component scores (all 0–1)
    esi_score: float = Field(0.0, ge=0.0, le=1.0)
    disposition_score: float = Field(0.0, ge=0.0, le=1.0)
    red_flags_score: float = Field(0.0, ge=0.0, le=1.0)
    category_score: float = Field(0.0, ge=0.0, le=1.0)
    diagnosis_score: float = Field(0.0, ge=0.0, le=1.0)
    reasoning_score: float = Field(0.0, ge=0.0, le=1.0)

    breakdown: Dict[str, Any] = Field(default_factory=dict)


# ─────────────────────────────────────────────
# OpenEnv: Step result & State
# ─────────────────────────────────────────────

class StepResult(BaseModel):
    observation: TriageObservation
    reward: float = Field(..., ge=0.0, le=1.0)
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)


class EnvironmentState(BaseModel):
    task_name: str
    scenario_id: str
    step_number: int
    max_steps: int
    cumulative_reward: float
    rewards_history: List[float] = Field(default_factory=list)
    done: bool
    last_action: Optional[Dict[str, Any]] = None
    last_reward_breakdown: Optional[Dict[str, Any]] = None
