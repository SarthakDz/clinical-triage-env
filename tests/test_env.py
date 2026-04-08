"""
Clinical Triage Env — Test Suite

Tests:
  - reset() returns valid TriageObservation
  - step() returns valid StepResult with reward in [0, 1]
  - state() returns EnvironmentState
  - All 3 tasks run without error
  - Graders are deterministic (same input → same output)
  - Reward is always in [0.0, 1.0]
  - Done flag is set correctly at max_steps
  - Perfect action scores near 1.0
  - Worst action scores near 0.0
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from clinical_triage.env import ClinicialTriageEnv
from clinical_triage.graders import grade
from clinical_triage.models import TriageAction
from clinical_triage.scenarios import SCENARIOS


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def perfect_action_for(scenario: dict) -> TriageAction:
    gt = scenario["ground_truth"]
    return TriageAction(
        esi_level=gt["esi_level"],
        complaint_category=gt["complaint_category"],
        red_flags=gt["red_flags"],
        disposition=gt["disposition"],
        primary_diagnosis=gt["primary_diagnosis"],
        reasoning=" ".join(gt["reasoning_keywords"]),
        confidence=0.9,
    )


def worst_action() -> TriageAction:
    return TriageAction(
        esi_level=5,
        complaint_category="other",
        red_flags=[],
        disposition="discharge",
        primary_diagnosis="unknown",
        reasoning="no clinical findings identified",
        confidence=0.0,
    )


# ─────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────

def test_reset_all_tasks():
    for task in ["chief_complaint_triage", "vitals_assessment", "differential_diagnosis"]:
        env = ClinicialTriageEnv(task_name=task, seed=0)
        obs = env.reset()
        assert obs.task_name == task, f"Wrong task: {obs.task_name}"
        assert obs.step_number == 0
        assert obs.patient_id != ""
        assert obs.chief_complaint != ""
        print(f"  PASS reset() task={task}")


def test_step_returns_valid_reward():
    for task in ["chief_complaint_triage", "vitals_assessment", "differential_diagnosis"]:
        env = ClinicialTriageEnv(task_name=task, seed=0)
        env.reset()
        action = TriageAction(
            esi_level=2,
            complaint_category="cardiac",
            red_flags=["chest_pain"],
            disposition="ed_immediate",
            primary_diagnosis="acs",
            reasoning="Chest pain with radiation suggests ACS.",
            confidence=0.8,
        )
        result = env.step(action)
        assert 0.0 <= result.reward <= 1.0, f"Reward out of range: {result.reward}"
        assert isinstance(result.done, bool)
        print(f"  PASS step() reward={result.reward:.4f} task={task}")


def test_state_returns_valid():
    env = ClinicialTriageEnv(task_name="vitals_assessment", seed=1)
    env.reset()
    state = env.state()
    assert state.task_name == "vitals_assessment"
    assert state.step_number == 0
    assert state.done is False
    print("  PASS state()")


def test_done_at_max_steps():
    for task, max_s in [("chief_complaint_triage", 2), ("vitals_assessment", 3), ("differential_diagnosis", 4)]:
        env = ClinicialTriageEnv(task_name=task, seed=2)
        env.reset()
        action = TriageAction(
            esi_level=3, complaint_category="other", red_flags=[],
            disposition="ed_standard", primary_diagnosis="unknown",
            reasoning="test action", confidence=0.5,
        )
        result = None
        for i in range(max_s):
            result = env.step(action)
        assert result is not None and result.done is True, f"done not set at step {max_s} for {task}"
        print(f"  PASS done at max_steps={max_s} task={task}")


def test_deterministic_graders():
    for task in ["chief_complaint_triage", "vitals_assessment", "differential_diagnosis"]:
        scenario = SCENARIOS[task][0]
        gt = scenario["ground_truth"]
        action = TriageAction(
            esi_level=2, complaint_category="cardiac", red_flags=["chest_pain", "diaphoresis"],
            disposition="ed_immediate", primary_diagnosis="acs",
            reasoning="myocardial infarction suspected based on symptoms",
            confidence=0.8,
        )
        r1 = grade(task, action, gt, step=1)
        r2 = grade(task, action, gt, step=1)
        assert r1.total == r2.total, f"Non-deterministic grader: {r1.total} vs {r2.total}"
        print(f"  PASS deterministic grader task={task}")


def test_perfect_action_scores_high():
    for task in ["chief_complaint_triage", "vitals_assessment", "differential_diagnosis"]:
        scenario = SCENARIOS[task][0]
        gt = scenario["ground_truth"]
        action = perfect_action_for(scenario)
        reward = grade(task, action, gt, step=1)
        assert reward.total >= 0.7, f"Perfect action scored too low: {reward.total} for {task}"
        print(f"  PASS perfect action score={reward.total:.4f} task={task}")


def test_worst_action_scores_low():
    # For an ESI 1 patient (critical), scoring ESI 5 + discharge should be very low
    scenario = SCENARIOS["chief_complaint_triage"][2]  # easy_003: cardiac arrest, ESI 1
    gt = scenario["ground_truth"]
    action = worst_action()
    reward = grade("chief_complaint_triage", action, gt, step=1)
    assert reward.total <= 0.3, f"Worst action scored too high: {reward.total}"
    print(f"  PASS worst action score={reward.total:.4f}")


def test_reward_always_in_range():
    import random
    rng = random.Random(99)
    for task in ["chief_complaint_triage", "vitals_assessment", "differential_diagnosis"]:
        for scenario in SCENARIOS[task]:
            gt = scenario["ground_truth"]
            for _ in range(5):
                action = TriageAction(
                    esi_level=rng.randint(1, 5),
                    complaint_category=rng.choice(["cardiac", "respiratory", "neurological", "gi", "other"]),
                    red_flags=rng.choice([[], ["fever"], ["hypotension", "tachycardia"]]),
                    disposition=rng.choice(["resuscitation", "ed_immediate", "ed_standard", "urgent_care", "discharge"]),
                    primary_diagnosis="test",
                    reasoning="random test action for reward range validation",
                    confidence=rng.random(),
                )
                for step in range(1, 5):
                    reward = grade(task, action, gt, step=step)
                    assert 0.0 <= reward.total <= 1.0, \
                        f"Reward out of range: {reward.total} (task={task}, step={step})"
    print("  PASS all rewards in [0.0, 1.0]")


def test_full_episode_easy():
    env = ClinicialTriageEnv(task_name="chief_complaint_triage", seed=0)
    obs = env.reset()
    rewards = []
    for _ in range(2):
        result = env.step(TriageAction(
            esi_level=2, complaint_category="cardiac", red_flags=["chest_pain"],
            disposition="ed_immediate", primary_diagnosis="acs",
            reasoning="crushing chest pain with radiation to left arm and diaphoresis suggests STEMI",
            confidence=0.85,
        ))
        rewards.append(result.reward)
        if result.done:
            break
    assert result.done is True
    assert len(rewards) == 2
    print(f"  PASS full easy episode rewards={[round(r,3) for r in rewards]}")


# ─────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_reset_all_tasks,
        test_step_returns_valid_reward,
        test_state_returns_valid,
        test_done_at_max_steps,
        test_deterministic_graders,
        test_perfect_action_scores_high,
        test_worst_action_scores_low,
        test_reward_always_in_range,
        test_full_episode_easy,
    ]

    passed = 0
    failed = 0
    for test_fn in tests:
        print(f"\nRunning {test_fn.__name__}...")
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  FAIL: {e}")
            failed += 1

    print(f"\n{'='*40}")
    print(f"Results: {passed}/{len(tests)} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
