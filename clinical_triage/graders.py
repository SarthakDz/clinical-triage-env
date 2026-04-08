"""
Clinical Triage Environment — Graders

Deterministic, reproducible graders for all three tasks.
Each grader returns a TriageReward with decomposed component scores.

Grading philosophy:
  - Exact match scores more than partial credit
  - ESI within ±1 is a soft penalty (adjacent but wrong is still wrong in real triage)
  - Red flags graded via F1 (precision × recall), rewarding completeness
  - Reasoning quality scored via keyword overlap (deterministic, not LLM-based)
  - Penalise over-confident wrong answers
"""

from __future__ import annotations
from typing import Any, Dict, List, Set, Tuple

from clinical_triage.models import TriageAction, TriageReward


# ─────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────

def _esi_score(predicted: int, expected: int) -> Tuple[float, str]:
    """
    ESI scoring:
      exact match  → 1.0
      ±1 off       → 0.4   (adjacent means different resource level)
      ±2 off       → 0.1
      >2 off       → 0.0
    """
    diff = abs(predicted - expected)
    if diff == 0:
        return 1.0, f"Exact ESI match ({expected})"
    if diff == 1:
        return 0.4, f"ESI off by 1 (predicted {predicted}, expected {expected})"
    if diff == 2:
        return 0.1, f"ESI off by 2 (predicted {predicted}, expected {expected})"
    return 0.0, f"ESI critically wrong (predicted {predicted}, expected {expected})"


def _disposition_score(predicted: str, expected: str) -> Tuple[float, str]:
    """
    Disposition scoring with partial credit for same urgency tier.
    Tiers: [resuscitation], [ed_immediate], [ed_standard], [urgent_care], [primary_care, discharge]
    """
    tiers = [
        {"resuscitation"},
        {"ed_immediate"},
        {"ed_standard"},
        {"urgent_care"},
        {"primary_care", "discharge"},
    ]
    pred = predicted.lower().strip()
    exp = expected.lower().strip()

    if pred == exp:
        return 1.0, f"Exact disposition match ({exp})"

    pred_tier = next((i for i, t in enumerate(tiers) if pred in t), -1)
    exp_tier = next((i for i, t in enumerate(tiers) if exp in t), -1)

    if pred_tier == -1:
        return 0.0, f"Unknown disposition: {pred}"

    tier_diff = abs(pred_tier - exp_tier)
    if tier_diff == 0:
        return 0.8, f"Same urgency tier, different label ({pred} vs {exp})"
    if tier_diff == 1:
        return 0.3, f"Adjacent tier ({pred} vs {exp})"
    return 0.0, f"Wrong tier — under/over triaged ({pred} vs {exp})"


def _red_flags_score(
    predicted_flags: List[str],
    expected_flags: List[str],
) -> Tuple[float, str]:
    """
    F1-score on red flags.
    Normalised string matching (lowercase, strip underscores/hyphens).
    """
    def normalise(flags: List[str]) -> Set[str]:
        return {f.lower().replace("_", " ").replace("-", " ").strip() for f in flags}

    pred_set = normalise(predicted_flags)
    exp_set = normalise(expected_flags)

    if not exp_set:
        # No red flags expected — penalise false alarms
        if not pred_set:
            return 1.0, "Correct — no red flags expected or predicted"
        fp_penalty = min(1.0, len(pred_set) * 0.15)
        return max(0.0, 1.0 - fp_penalty), f"False alarms: {len(pred_set)} unexpected flags"

    if not pred_set:
        return 0.0, "No red flags identified (missed all)"

    tp = len(pred_set & exp_set)
    fp = len(pred_set - exp_set)
    fn = len(exp_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    detail = (
        f"TP={tp}, FP={fp}, FN={fn} | "
        f"P={precision:.2f} R={recall:.2f} F1={f1:.2f}"
    )
    return round(f1, 4), detail


def _category_score(predicted: str, expected: str) -> Tuple[float, str]:
    pred = predicted.lower().strip()
    exp = expected.lower().strip()
    if pred == exp:
        return 1.0, f"Correct category: {exp}"
    # Partial credit for clinically related categories
    related = {
        frozenset({"cardiac", "respiratory"}),
        frozenset({"infectious", "gi"}),
        frozenset({"neurological", "psychiatric"}),
        frozenset({"trauma", "toxicological"}),
        frozenset({"obstetric", "gi"}),
    }
    for pair in related:
        if pred in pair and exp in pair:
            return 0.4, f"Related category ({pred} vs {exp})"
    return 0.0, f"Wrong category ({pred} vs {exp})"


def _diagnosis_score(predicted: str, expected: str) -> Tuple[float, str]:
    if not predicted:
        return 0.0, "No diagnosis provided"
    pred = predicted.lower().replace("_", " ").replace("-", " ")
    exp = expected.lower().replace("_", " ").replace("-", " ")
    if pred == exp:
        return 1.0, f"Exact diagnosis match"
    # Partial: check if key term from expected is in prediction
    key_terms = exp.split()
    key_terms = [t for t in key_terms if len(t) > 3]
    matches = sum(1 for t in key_terms if t in pred)
    if key_terms and matches > 0:
        score = matches / len(key_terms)
        return round(score * 0.7, 4), f"Partial diagnosis match ({matches}/{len(key_terms)} key terms)"
    return 0.0, f"Incorrect diagnosis ({pred} vs {exp})"


def _reasoning_score(reasoning: str, keywords: List[str]) -> Tuple[float, str]:
    if not keywords:
        return 0.5, "No keywords defined for this scenario"
    text = reasoning.lower()
    matched = [kw for kw in keywords if kw.lower() in text]
    score = len(matched) / len(keywords)
    return round(min(score, 1.0), 4), f"Matched {len(matched)}/{len(keywords)} reasoning keywords"


def _confidence_calibration_penalty(confidence: float, actual_score: float) -> float:
    """Penalise over-confidence on wrong answers."""
    if confidence > 0.8 and actual_score < 0.4:
        return -0.05  # small penalty for high confidence + poor performance
    return 0.0


# ─────────────────────────────────────────────
# Task-specific graders
# ─────────────────────────────────────────────

def grade_easy(
    action: TriageAction,
    ground_truth: Dict[str, Any],
    step: int,
) -> TriageReward:
    """
    Easy task: chief_complaint_triage
    Weights: ESI 50%, Disposition 30%, Category 20%
    (Red flags and diagnosis are bonus on step 2)
    """
    esi_s, esi_detail = _esi_score(action.esi_level, ground_truth["esi_level"])
    disp_s, disp_detail = _disposition_score(action.disposition, ground_truth["disposition"])
    cat_s, cat_detail = _category_score(action.complaint_category, ground_truth["complaint_category"])
    flag_s, flag_detail = _red_flags_score(action.red_flags, ground_truth["red_flags"])
    reason_s, reason_detail = _reasoning_score(action.reasoning, ground_truth["reasoning_keywords"])

    if step == 1:
        # Initial assessment: ESI + disposition + category
        total = (esi_s * 0.50) + (disp_s * 0.30) + (cat_s * 0.20)
    else:
        # Step 2: full grading with flags and reasoning
        total = (esi_s * 0.40) + (disp_s * 0.25) + (cat_s * 0.15) + (flag_s * 0.10) + (reason_s * 0.10)

    total += _confidence_calibration_penalty(action.confidence, total)
    total = round(max(0.0, min(1.0, total)), 4)

    return TriageReward(
        total=total,
        esi_score=esi_s,
        disposition_score=disp_s,
        red_flags_score=flag_s,
        category_score=cat_s,
        reasoning_score=reason_s,
        breakdown={
            "step": step,
            "esi": esi_detail,
            "disposition": disp_detail,
            "category": cat_detail,
            "red_flags": flag_detail,
            "reasoning": reason_detail,
        },
    )


def grade_medium(
    action: TriageAction,
    ground_truth: Dict[str, Any],
    step: int,
) -> TriageReward:
    """
    Medium task: vitals_assessment
    Weights: Red flags 35%, ESI 25%, Disposition 25%, Reasoning 15%
    Red flags are the primary signal — agents must pick up on vitals.
    """
    esi_s, esi_detail = _esi_score(action.esi_level, ground_truth["esi_level"])
    disp_s, disp_detail = _disposition_score(action.disposition, ground_truth["disposition"])
    cat_s, cat_detail = _category_score(action.complaint_category, ground_truth["complaint_category"])
    flag_s, flag_detail = _red_flags_score(action.red_flags, ground_truth["red_flags"])
    diag_s, diag_detail = _diagnosis_score(action.primary_diagnosis or "", ground_truth["primary_diagnosis"])
    reason_s, reason_detail = _reasoning_score(action.reasoning, ground_truth["reasoning_keywords"])

    if step == 1:
        # Early step: focus on initial read of vitals
        total = (esi_s * 0.35) + (flag_s * 0.35) + (disp_s * 0.20) + (cat_s * 0.10)
    elif step == 2:
        # Mid: incorporate labs/additional info
        total = (flag_s * 0.30) + (esi_s * 0.25) + (disp_s * 0.20) + (diag_s * 0.15) + (reason_s * 0.10)
    else:
        # Final: full evaluation
        total = (flag_s * 0.25) + (esi_s * 0.20) + (disp_s * 0.20) + (diag_s * 0.20) + (reason_s * 0.15)

    total += _confidence_calibration_penalty(action.confidence, total)
    total = round(max(0.0, min(1.0, total)), 4)

    return TriageReward(
        total=total,
        esi_score=esi_s,
        disposition_score=disp_s,
        red_flags_score=flag_s,
        category_score=cat_s,
        diagnosis_score=diag_s,
        reasoning_score=reason_s,
        breakdown={
            "step": step,
            "esi": esi_detail,
            "disposition": disp_detail,
            "category": cat_detail,
            "red_flags": flag_detail,
            "diagnosis": diag_detail,
            "reasoning": reason_detail,
        },
    )


def grade_hard(
    action: TriageAction,
    ground_truth: Dict[str, Any],
    step: int,
) -> TriageReward:
    """
    Hard task: differential_diagnosis
    Weights: Diagnosis 30%, Red flags 20%, ESI 20%, Disposition 15%, Reasoning 15%
    Tests full clinical reasoning — agents must identify the correct diagnosis
    from a complex multi-system presentation.
    """
    esi_s, esi_detail = _esi_score(action.esi_level, ground_truth["esi_level"])
    disp_s, disp_detail = _disposition_score(action.disposition, ground_truth["disposition"])
    cat_s, cat_detail = _category_score(action.complaint_category, ground_truth["complaint_category"])
    flag_s, flag_detail = _red_flags_score(action.red_flags, ground_truth["red_flags"])
    diag_s, diag_detail = _diagnosis_score(action.primary_diagnosis or "", ground_truth["primary_diagnosis"])
    reason_s, reason_detail = _reasoning_score(action.reasoning, ground_truth["reasoning_keywords"])

    if step == 1:
        # First impression: ESI + category + initial flags
        total = (esi_s * 0.30) + (cat_s * 0.25) + (flag_s * 0.25) + (disp_s * 0.20)
    elif step == 2:
        # Differential: diagnosis comes in
        total = (diag_s * 0.35) + (flag_s * 0.25) + (esi_s * 0.20) + (disp_s * 0.20)
    elif step == 3:
        # Labs/imaging available: refine
        total = (diag_s * 0.30) + (reason_s * 0.25) + (flag_s * 0.20) + (disp_s * 0.15) + (esi_s * 0.10)
    else:
        # Final: complete clinical picture
        total = (diag_s * 0.30) + (reason_s * 0.20) + (flag_s * 0.20) + (disp_s * 0.15) + (esi_s * 0.15)

    total += _confidence_calibration_penalty(action.confidence, total)
    total = round(max(0.0, min(1.0, total)), 4)

    return TriageReward(
        total=total,
        esi_score=esi_s,
        disposition_score=disp_s,
        red_flags_score=flag_s,
        category_score=cat_s,
        diagnosis_score=diag_s,
        reasoning_score=reason_s,
        breakdown={
            "step": step,
            "esi": esi_detail,
            "disposition": disp_detail,
            "category": cat_detail,
            "red_flags": flag_detail,
            "diagnosis": diag_detail,
            "reasoning": reason_detail,
        },
    )


# ─────────────────────────────────────────────
# Grader dispatch
# ─────────────────────────────────────────────

GRADERS = {
    "chief_complaint_triage": grade_easy,
    "vitals_assessment": grade_medium,
    "differential_diagnosis": grade_hard,
}


def grade(
    task_name: str,
    action: TriageAction,
    ground_truth: Dict[str, Any],
    step: int,
) -> TriageReward:
    grader = GRADERS.get(task_name)
    if grader is None:
        raise ValueError(f"Unknown task: {task_name}")
    return grader(action, ground_truth, step)
