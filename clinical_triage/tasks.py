"""
Clinical Triage Environment — Task Definitions

Each task defines:
  - name, description, difficulty
  - max_steps and per-step clinical info reveal logic
  - feedback generation (what the environment tells the agent after each step)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class TaskDefinition:
    name: str
    description: str
    difficulty: str          # easy | medium | hard
    max_steps: int
    scenario_pool: str       # key into SCENARIOS dict


TASK_REGISTRY: Dict[str, TaskDefinition] = {
    "chief_complaint_triage": TaskDefinition(
        name="chief_complaint_triage",
        description=(
            "Assign the correct ESI (Emergency Severity Index) level, complaint category, "
            "and disposition for a patient based on their chief complaint and basic vitals. "
            "ESI levels: 1=immediate resuscitation, 2=emergent, 3=urgent, 4=less urgent, 5=non-urgent."
        ),
        difficulty="easy",
        max_steps=2,
        scenario_pool="chief_complaint_triage",
    ),
    "vitals_assessment": TaskDefinition(
        name="vitals_assessment",
        description=(
            "Interpret a full set of patient vitals, identify all abnormal values as red flags, "
            "and determine the correct ESI level and disposition. "
            "Additional clinical information is revealed at step 2. "
            "Pay attention to: HR, BP, RR, SpO2, temperature, GCS, and their combinations."
        ),
        difficulty="medium",
        max_steps=3,
        scenario_pool="vitals_assessment",
    ),
    "differential_diagnosis": TaskDefinition(
        name="differential_diagnosis",
        description=(
            "Perform a full clinical assessment of a complex multi-system presentation. "
            "Identify the most likely primary diagnosis, all critical red flags, correct ESI level, "
            "appropriate disposition, and provide detailed clinical reasoning. "
            "Lab results and imaging are progressively revealed across steps."
        ),
        difficulty="hard",
        max_steps=4,
        scenario_pool="differential_diagnosis",
    ),
}


def get_task(task_name: str) -> TaskDefinition:
    task = TASK_REGISTRY.get(task_name)
    if task is None:
        available = list(TASK_REGISTRY.keys())
        raise ValueError(f"Unknown task '{task_name}'. Available: {available}")
    return task


def get_all_task_names() -> List[str]:
    return list(TASK_REGISTRY.keys())


def build_step_feedback(
    task_name: str,
    step: int,
    reward_total: float,
    reward_breakdown: Dict[str, Any],
    ground_truth: Dict[str, Any],
    action_dict: Dict[str, Any],
) -> str:
    """
    Generates plain-text feedback shown to the agent at the next observation.
    Provides partial progress signals without revealing the full ground truth.
    """
    lines: List[str] = []

    esi_score = reward_breakdown.get("esi_score", 0)
    disp_score = reward_breakdown.get("disposition_score", 0)
    flag_score = reward_breakdown.get("red_flags_score", 0)

    # Performance tier messaging
    if reward_total >= 0.85:
        lines.append("FEEDBACK: Excellent triage decision. Continue with updated clinical information.")
    elif reward_total >= 0.60:
        lines.append("FEEDBACK: Reasonable assessment. Review the following before proceeding.")
    elif reward_total >= 0.35:
        lines.append("FEEDBACK: Partially correct. Significant gaps remain — reassess carefully.")
    else:
        lines.append("FEEDBACK: Triage decision needs major revision. Critical findings may be missed.")

    # ESI hint
    if esi_score < 0.5:
        expected_esi = ground_truth["esi_level"]
        predicted_esi = action_dict.get("esi_level", "?")
        if predicted_esi != "?":
            direction = "higher" if predicted_esi > expected_esi else "lower"
            lines.append(f"HINT — ESI: Your ESI {predicted_esi} appears to {['undertriage','overtriage'][predicted_esi > expected_esi]}. Consider going {direction}.")

    # Disposition hint
    if disp_score < 0.5:
        lines.append("HINT — Disposition: Review the urgency level — patient may need a different care pathway.")

    # Red flags hint (medium/hard only)
    if task_name in ("vitals_assessment", "differential_diagnosis") and flag_score < 0.5:
        predicted_flags = set(f.lower() for f in action_dict.get("red_flags", []))
        expected_flags = set(f.lower() for f in ground_truth["red_flags"])
        missed = expected_flags - predicted_flags
        if missed:
            # Reveal category of missed flags but not exact names
            lines.append(f"HINT — Red flags: {len(missed)} critical finding(s) not yet identified.")

    return " | ".join(lines) if lines else "FEEDBACK: Assessment recorded."


def build_additional_info(scenario: Dict[str, Any], step: int) -> str:
    """Returns the additional clinical info to reveal at a given step."""
    additional = scenario.get("additional_info", {})
    return additional.get(step, "")
