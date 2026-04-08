"""
Clinical Triage Env — Inference Script
=======================================

Runs an LLM agent against all three tasks and emits structured logs.

REQUIRED ENV VARS:
    API_BASE_URL   LLM API endpoint  (default: HF router)
    MODEL_NAME     Model identifier  (default: Qwen2.5-72B-Instruct)
    HF_TOKEN       Hugging Face / API key

STDOUT FORMAT (exact — no deviation):
    [START] task=<task_name> env=clinical-triage-env model=<model_name>
    [STEP]  step=<n> action=<str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...>

Usage:
    python inference.py
    CLINICAL_TRIAGE_TASK=vitals_assessment python inference.py
    CLINICAL_TRIAGE_TASK=all python inference.py      # runs all 3 tasks
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
import time
from typing import Any, Dict, List, Optional

import httpx
from openai import OpenAI

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

API_KEY: str = os.getenv("HF_TOKEN") or os.getenv("API_KEY") or "no-key"
API_BASE_URL: str = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME: str = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
ENV_BASE_URL: str = os.getenv("ENV_BASE_URL", "http://localhost:7860")
TASK_NAME: str = os.getenv("CLINICAL_TRIAGE_TASK", "all")   # all | specific task name
BENCHMARK: str = "clinical-triage-env"

# Per-task step limits (must finish in <20 min total)
MAX_STEPS_PER_TASK: Dict[str, int] = {
    "chief_complaint_triage": 2,
    "vitals_assessment": 3,
    "differential_diagnosis": 4,
}
SUCCESS_THRESHOLD: float = 0.50
TEMPERATURE: float = 0.2   # Low temperature for reproducibility
MAX_TOKENS: int = 600

ALL_TASKS: List[str] = [
    "chief_complaint_triage",
    "vitals_assessment",
    "differential_diagnosis",
]

# ─────────────────────────────────────────────
# Logging helpers  (exact format per spec)
# ─────────────────────────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    # Sanitise action string: single line, no internal newlines
    action_str = action.replace("\n", " ").replace("\r", "")[:200]
    print(
        f"[STEP] step={step} action={action_str} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ─────────────────────────────────────────────
# Environment HTTP client
# ─────────────────────────────────────────────

class TriageEnvClient:
    """Thin HTTP wrapper around the FastAPI environment server."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(timeout=30.0)

    def reset(self, task_name: str, seed: int = 42) -> Dict[str, Any]:
        resp = self._http.post(
            f"{self.base_url}/reset",
            json={"task_name": task_name, "seed": seed},
        )
        resp.raise_for_status()
        return resp.json()

    def step(self, action: Dict[str, Any]) -> Dict[str, Any]:
        resp = self._http.post(f"{self.base_url}/step", json=action)
        resp.raise_for_status()
        return resp.json()

    def state(self) -> Dict[str, Any]:
        resp = self._http.get(f"{self.base_url}/state")
        resp.raise_for_status()
        return resp.json()

    def close(self) -> None:
        self._http.close()


# ─────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
You are an experienced Emergency Medicine physician acting as a triage agent.
Given a patient presentation, you must make a clinical triage decision.

You MUST respond with a single valid JSON object — no markdown, no explanation outside the JSON.

The JSON must have exactly these fields:
{
  "esi_level": <integer 1-5>,
  "complaint_category": <one of: cardiac|respiratory|neurological|trauma|gi|infectious|psychiatric|toxicological|obstetric|other>,
  "red_flags": [<list of red flag strings>],
  "disposition": <one of: resuscitation|ed_immediate|ed_standard|urgent_care|primary_care|discharge>,
  "primary_diagnosis": "<your primary suspected diagnosis>",
  "reasoning": "<your clinical reasoning in 2-3 sentences>",
  "confidence": <float 0.0-1.0>
}

ESI Level Guide:
  1 = Immediate resuscitation required, life-threatening
  2 = High-risk situation, severe pain/distress, confused/lethargic
  3 = Stable but requires multiple ED resources
  4 = Stable, requires 1 resource
  5 = Non-urgent, no resources needed

Disposition Guide:
  resuscitation  = ESI 1 — immediate life-saving intervention
  ed_immediate   = ESI 1-2 — rapid physician evaluation <15 min
  ed_standard    = ESI 2-3 — ED evaluation within 30 min
  urgent_care    = ESI 3-4 — can be seen at urgent care
  primary_care   = ESI 4-5 — follow up with PCP
  discharge      = ESI 5 — no intervention needed today
""").strip()


def build_user_prompt(obs: Dict[str, Any], step: int) -> str:
    """Converts the environment observation into a clinical prompt."""
    p = obs.get("patient_info", {})
    v = obs.get("vitals", {})

    # Format vitals
    vitals_parts = []
    if v.get("heart_rate"):
        vitals_parts.append(f"HR {v['heart_rate']} bpm")
    if v.get("systolic_bp") and v.get("diastolic_bp"):
        vitals_parts.append(f"BP {v['systolic_bp']}/{v['diastolic_bp']} mmHg")
    if v.get("respiratory_rate"):
        vitals_parts.append(f"RR {v['respiratory_rate']} /min")
    if v.get("spo2"):
        vitals_parts.append(f"SpO2 {v['spo2']}%")
    if v.get("temperature_c"):
        vitals_parts.append(f"Temp {v['temperature_c']}°C")
    if v.get("gcs"):
        vitals_parts.append(f"GCS {v['gcs']}")
    if v.get("pain_score") is not None:
        vitals_parts.append(f"Pain {v['pain_score']}/10")
    vitals_str = ", ".join(vitals_parts) if vitals_parts else "Not all vitals available"

    history = obs.get("history", {})
    hx_parts = []
    if history.get("conditions"):
        hx_parts.append(f"PMH: {', '.join(history['conditions'])}")
    if history.get("medications"):
        hx_parts.append(f"Meds: {', '.join(history['medications'])}")
    if history.get("allergies"):
        hx_parts.append(f"Allergies: {', '.join(history['allergies'])}")

    prompt = textwrap.dedent(f"""
        TASK: {obs.get('task_name', '')} (Step {step}/{obs.get('max_steps', '?')})

        PATIENT:
          Age/Gender: {p.get('age', '?')}{p.get('gender', '')[0].upper() if p.get('gender') else ''}
          Chief Complaint: {obs.get('chief_complaint', '')}

        VITALS: {vitals_str}

        SYMPTOMS: {', '.join(obs.get('symptoms', [])) or 'None documented'}

        HISTORY: {' | '.join(hx_parts) or 'No significant history'}

        ADDITIONAL INFO: {obs.get('additional_info', 'None at this step')}

        PREVIOUS FEEDBACK: {obs.get('feedback', 'First assessment — no prior feedback')}

        Provide your triage decision as a JSON object.
    """).strip()
    return prompt


# ─────────────────────────────────────────────
# Agent decision
# ─────────────────────────────────────────────

def get_triage_decision(
    client: OpenAI,
    obs: Dict[str, Any],
    step: int,
    history: List[Dict],
) -> Dict[str, Any]:
    """Calls the LLM and returns a parsed triage action dict."""
    user_prompt = build_user_prompt(obs, step)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Include last 2 turns of history for context
    messages.extend(history[-4:])
    messages.append({"role": "user", "content": user_prompt})

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        raw = (completion.choices[0].message.content or "").strip()

        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        action = json.loads(raw)

        # Validate and sanitise required fields
        action.setdefault("esi_level", 3)
        action.setdefault("complaint_category", "other")
        action.setdefault("red_flags", [])
        action.setdefault("disposition", "ed_standard")
        action.setdefault("primary_diagnosis", "")
        action.setdefault("reasoning", "Clinical assessment based on presented information.")
        action.setdefault("confidence", 0.5)

        # Clamp values
        action["esi_level"] = max(1, min(5, int(action["esi_level"])))
        action["confidence"] = max(0.0, min(1.0, float(action["confidence"])))

        return action

    except json.JSONDecodeError as e:
        print(f"[DEBUG] JSON parse error: {e} | raw={raw[:200]}", flush=True)
        # Fallback default action
        return {
            "esi_level": 3,
            "complaint_category": "other",
            "red_flags": [],
            "disposition": "ed_standard",
            "primary_diagnosis": "assessment_incomplete",
            "reasoning": "Unable to parse LLM response. Defaulting to ESI 3.",
            "confidence": 0.1,
        }
    except Exception as e:
        print(f"[DEBUG] LLM call error: {e}", flush=True)
        return {
            "esi_level": 3,
            "complaint_category": "other",
            "red_flags": [],
            "disposition": "ed_standard",
            "primary_diagnosis": "error",
            "reasoning": f"Error: {str(e)[:100]}",
            "confidence": 0.0,
        }


# ─────────────────────────────────────────────
# Single task runner
# ─────────────────────────────────────────────

def run_task(
    task_name: str,
    env_client: TriageEnvClient,
    llm_client: OpenAI,
    seed: int = 42,
) -> float:
    """Run one complete episode. Returns final normalised score [0, 1]."""
    max_steps = MAX_STEPS_PER_TASK.get(task_name, 4)
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    history: List[Dict] = []

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        obs = env_client.reset(task_name=task_name, seed=seed)

        for step in range(1, max_steps + 1):
            # Get agent decision
            action = get_triage_decision(llm_client, obs, step, history)

            # Step the environment
            result = env_client.step(action)

            reward = float(result.get("reward", 0.0))
            done = bool(result.get("done", False))
            info = result.get("info", {})
            error = None

            rewards.append(reward)
            steps_taken = step

            # Log step (action summarised as key fields)
            action_summary = (
                f"esi={action['esi_level']} "
                f"disp={action['disposition']} "
                f"dx={action.get('primary_diagnosis','')[:30]} "
                f"flags={len(action.get('red_flags',[]))}"
            )
            log_step(step=step, action=action_summary, reward=reward, done=done, error=error)

            # Update conversation history
            history.append({"role": "assistant", "content": json.dumps(action)})

            # Get next observation
            if not done:
                obs = result.get("observation", obs)
            else:
                break

        # Score = mean reward across steps (each step already 0–1)
        score = sum(rewards) / len(rewards) if rewards else 0.0
        score = round(max(0.0, min(1.0, score)), 4)
        success = score >= SUCCESS_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Task error: {e}", flush=True)

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main() -> None:
    llm_client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    env_client = TriageEnvClient(base_url=ENV_BASE_URL)

    tasks_to_run = ALL_TASKS if TASK_NAME == "all" else [TASK_NAME]

    print(f"[DEBUG] Running {len(tasks_to_run)} task(s): {tasks_to_run}", flush=True)
    print(f"[DEBUG] Model: {MODEL_NAME} | Base URL: {API_BASE_URL}", flush=True)
    print(f"[DEBUG] Env: {ENV_BASE_URL}", flush=True)

    final_scores: Dict[str, float] = {}

    for task in tasks_to_run:
        try:
            score = run_task(
                task_name=task,
                env_client=env_client,
                llm_client=llm_client,
                seed=42,
            )
            final_scores[task] = score
        except Exception as e:
            print(f"[DEBUG] Failed task {task}: {e}", flush=True)
            final_scores[task] = 0.0

    env_client.close()

    # Summary
    print("\n[DEBUG] --- Final Scores ---", flush=True)
    for task, score in final_scores.items():
        print(f"[DEBUG]   {task}: {score:.3f}", flush=True)
    avg = sum(final_scores.values()) / len(final_scores) if final_scores else 0.0
    print(f"[DEBUG]   Average: {avg:.3f}", flush=True)


if __name__ == "__main__":
    main()
