"""
Clinical Triage Environment — Core Environment

Implements the full OpenEnv interface:
  reset()  → TriageObservation
  step()   → StepResult (observation, reward, done, info)
  state()  → EnvironmentState
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from clinical_triage.graders import grade
from clinical_triage.models import (
    EnvironmentState,
    StepResult,
    TriageAction,
    TriageObservation,
    TriageReward,
)
from clinical_triage.scenarios import SCENARIOS
from clinical_triage.tasks import (
    TaskDefinition,
    build_additional_info,
    build_step_feedback,
    get_all_task_names,
    get_task,
)


class ClinicialTriageEnv:
    """
    Clinical Triage & Treatment Plan Agent Environment.

    Simulates an emergency department triage workflow.
    The agent receives patient presentations and must make
    clinically accurate triage decisions.

    Tasks:
      chief_complaint_triage  — Easy   (2 steps)
      vitals_assessment       — Medium (3 steps)
      differential_diagnosis  — Hard   (4 steps)
    """

    VERSION = "1.0.0"

    def __init__(
        self,
        task_name: str = "chief_complaint_triage",
        scenario_index: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        self._task_def: TaskDefinition = get_task(task_name)
        self._scenario_index: Optional[int] = scenario_index
        self._rng = random.Random(seed)

        # Episode state
        self._scenario: Optional[Dict[str, Any]] = None
        self._step_number: int = 0
        self._rewards_history: List[float] = []
        self._done: bool = False
        self._last_action: Optional[Dict[str, Any]] = None
        self._last_reward_breakdown: Optional[Dict[str, Any]] = None

    # ─────────────────────────────────────────
    # OpenEnv interface
    # ─────────────────────────────────────────

    def reset(self, task_name: Optional[str] = None) -> TriageObservation:
        """
        Reset the environment and return the initial observation.
        Optionally switch to a different task.
        """
        if task_name is not None:
            self._task_def = get_task(task_name)

        pool = SCENARIOS[self._task_def.scenario_pool]

        if self._scenario_index is not None:
            idx = self._scenario_index % len(pool)
        else:
            idx = self._rng.randint(0, len(pool) - 1)

        self._scenario = pool[idx]
        self._step_number = 0
        self._rewards_history = []
        self._done = False
        self._last_action = None
        self._last_reward_breakdown = None

        return self._build_observation(feedback=None, additional_info=None)

    def step(self, action: TriageAction) -> StepResult:
        """
        Process the agent's triage action and return next observation + reward.
        """
        if self._done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")
        if self._scenario is None:
            raise RuntimeError("Environment not initialised. Call reset() first.")

        self._step_number += 1
        ground_truth = self._scenario["ground_truth"]

        # Grade the action
        reward_obj: TriageReward = grade(
            task_name=self._task_def.name,
            action=action,
            ground_truth=ground_truth,
            step=self._step_number,
        )
        reward = reward_obj.total
        self._rewards_history.append(reward)

        self._last_action = action.model_dump()
        self._last_reward_breakdown = {
            **reward_obj.breakdown,
            "esi_score": reward_obj.esi_score,
            "disposition_score": reward_obj.disposition_score,
            "red_flags_score": reward_obj.red_flags_score,
            "category_score": reward_obj.category_score,
            "diagnosis_score": reward_obj.diagnosis_score,
            "reasoning_score": reward_obj.reasoning_score,
        }

        # Determine done
        self._done = self._step_number >= self._task_def.max_steps

        # Build feedback and additional info for next step
        feedback = build_step_feedback(
            task_name=self._task_def.name,
            step=self._step_number,
            reward_total=reward,
            reward_breakdown=self._last_reward_breakdown,
            ground_truth=ground_truth,
            action_dict=self._last_action,
        )

        next_additional = ""
        if not self._done:
            next_additional = build_additional_info(
                scenario=self._scenario,
                step=self._step_number + 1,
            )

        next_obs = self._build_observation(
            feedback=feedback,
            additional_info=next_additional if not self._done else None,
        )

        info: Dict[str, Any] = {
            "reward_breakdown": self._last_reward_breakdown,
            "step": self._step_number,
            "scenario_id": self._scenario["scenario_id"],
            "task": self._task_def.name,
        }

        return StepResult(
            observation=next_obs,
            reward=reward,
            done=self._done,
            info=info,
        )

    def state(self) -> EnvironmentState:
        """Returns the current episode state (does not advance the episode)."""
        if self._scenario is None:
            return EnvironmentState(
                task_name=self._task_def.name,
                scenario_id="",
                step_number=0,
                max_steps=self._task_def.max_steps,
                cumulative_reward=0.0,
                rewards_history=[],
                done=False,
            )
        return EnvironmentState(
            task_name=self._task_def.name,
            scenario_id=self._scenario["scenario_id"],
            step_number=self._step_number,
            max_steps=self._task_def.max_steps,
            cumulative_reward=sum(self._rewards_history),
            rewards_history=list(self._rewards_history),
            done=self._done,
            last_action=self._last_action,
            last_reward_breakdown=self._last_reward_breakdown,
        )

    def close(self) -> None:
        """Clean up resources (no-op for this environment)."""
        pass

    # ─────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────

    def _build_observation(
        self,
        feedback: Optional[str],
        additional_info: Optional[str],
    ) -> TriageObservation:
        s = self._scenario
        return TriageObservation(
            patient_id=s["scenario_id"],
            task_name=self._task_def.name,
            task_description=self._task_def.description,
            step_number=self._step_number,
            max_steps=self._task_def.max_steps,
            patient_info=s["patient_info"],
            chief_complaint=s["chief_complaint"],
            vitals=s["vitals"],
            symptoms=s["symptoms"],
            history=s["history"],
            additional_info=additional_info or "",
            feedback=feedback,
        )

    @staticmethod
    def available_tasks() -> List[str]:
        return get_all_task_names()
