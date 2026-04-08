# 🏥 Clinical Triage & Treatment Plan Agent — OpenEnv Environment

An **OpenEnv-compliant** reinforcement learning environment that simulates
Emergency Department triage. An AI agent receives real patient presentations
and must make clinically accurate triage decisions across three difficulty levels.

[![OpenEnv](https://img.shields.io/badge/OpenEnv-compliant-blue)](https://openenv.ai)
[![HF Spaces](https://img.shields.io/badge/🤗-HuggingFace%20Space-yellow)](https://huggingface.co/spaces)

---

## Why This Environment?

Emergency triage is a **high-stakes, real-world task** where wrong decisions cost lives.
Globally, ED overcrowding and triage errors are a $40B+ problem. This environment
provides a rigorous, medically grounded benchmark for evaluating whether AI agents
can reason correctly under clinical uncertainty — a genuine gap in the current
RL/agent evaluation landscape.

---

## Environment Description

The environment simulates an ER intake workflow. At each step the agent receives
a structured patient observation (chief complaint, vitals, symptoms, history) and
must output a structured triage decision.

Clinical information is **progressively revealed** across steps — mirroring real
triage workflows where labs, imaging, and ECG results arrive over time. The agent
must update its assessment as new information appears.

---

## Action Space

```json
{
  "esi_level": 1,
  "complaint_category": "cardiac",
  "red_flags": ["chest_pain_with_radiation", "diaphoresis"],
  "disposition": "resuscitation",
  "primary_diagnosis": "STEMI",
  "reasoning": "58yo male with crushing chest pain radiating to left arm...",
  "confidence": 0.92
}
```

| Field | Type | Values |
|-------|------|--------|
| `esi_level` | int | 1 (resuscitation) → 5 (non-urgent) |
| `complaint_category` | str | cardiac \| respiratory \| neurological \| trauma \| gi \| infectious \| psychiatric \| toxicological \| obstetric \| other |
| `red_flags` | list[str] | Free-form list of identified red-flag signs |
| `disposition` | str | resuscitation \| ed_immediate \| ed_standard \| urgent_care \| primary_care \| discharge |
| `primary_diagnosis` | str | Free-form suspected diagnosis |
| `reasoning` | str | Clinical reasoning (min 10 chars) |
| `confidence` | float | 0.0 – 1.0 |

---

## Observation Space

```json
{
  "patient_id": "hard_001",
  "task_name": "differential_diagnosis",
  "task_description": "...",
  "step_number": 1,
  "max_steps": 4,
  "patient_info": {"age": 34, "gender": "female", "weight_kg": 68},
  "chief_complaint": "Sudden onset sharp chest pain, worse with breathing...",
  "vitals": {
    "heart_rate": 118,
    "systolic_bp": 105,
    "diastolic_bp": 68,
    "respiratory_rate": 26,
    "spo2": 91.0,
    "temperature_c": 37.4,
    "pain_score": 7
  },
  "symptoms": ["pleuritic_chest_pain", "dyspnea", "right_leg_edema"],
  "history": {
    "conditions": [],
    "medications": ["oral_contraceptives"],
    "allergies": []
  },
  "additional_info": "",
  "feedback": null,
  "action_instructions": "..."
}
```

---

## Tasks

### Task 1 — `chief_complaint_triage` ★ Easy (2 steps)

**Objective:** Given a chief complaint and basic vitals, assign the correct ESI level,
complaint category, and disposition.

**Scenarios include:** STEMI presentation, minor laceration, cardiac arrest, pharyngitis, SAH.

**Reward weights (step 1):** ESI 50% | Disposition 30% | Category 20%
**Reward weights (step 2):** ESI 40% | Disposition 25% | Category 15% | Red flags 10% | Reasoning 10%

**Expected frontier model score:** 0.70 – 0.90

---

### Task 2 — `vitals_assessment` ★★ Medium (3 steps)

**Objective:** Interpret a full set of vitals, identify all abnormal values as specific
red flags, and determine the correct ESI and disposition. Additional labs are revealed
at step 2.

**Scenarios include:** Septic shock, severe asthma, ischemic stroke, anaphylaxis, UTI.

**Reward weights:** Red flags F1 35% | ESI 25% | Disposition 20–25% | Diagnosis 15% | Reasoning 10–15%

**Expected frontier model score:** 0.50 – 0.75

---

### Task 3 — `differential_diagnosis` ★★★ Hard (4 steps)

**Objective:** Fully work up a complex multi-system presentation across 4 steps as
labs, imaging, and specialist results are progressively revealed. Must identify the
correct primary diagnosis, complete red flag set, ESI, disposition, and clinical reasoning.

**Scenarios include:** Massive PE, acute pancreatitis, ectopic pregnancy, Type A aortic
dissection, severe community-acquired pneumonia with sepsis.

**Reward weights:** Diagnosis 30% | Red flags 20% | Reasoning 20% | Disposition 15% | ESI 15%

**Expected frontier model score:** 0.30 – 0.65

---

## Reward Function

Rewards are **decomposed and partial** — the agent receives meaningful signal at every step.

```
reward = Σ (component_weight × component_score)

ESI score:
  exact match  → 1.0
  ±1 off       → 0.4
  ±2 off       → 0.1
  >2 off       → 0.0

Disposition score:
  exact match     → 1.0
  same tier       → 0.8
  adjacent tier   → 0.3
  wrong tier      → 0.0

Red flags score:
  F1 = 2 × precision × recall / (precision + recall)
  (no expected flags + no predicted → 1.0)

Reasoning score:
  keyword match ratio across gold-standard clinical keywords

Confidence calibration:
  penalty of -0.05 if confidence > 0.8 AND total score < 0.4
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/reset` | Reset episode, optionally set task/seed |
| POST | `/step` | Submit triage action, get next obs + reward |
| GET | `/state` | Get current episode state |
| GET | `/health` | Health check |
| GET | `/tasks` | List available tasks |
| GET | `/docs` | OpenAPI interactive docs |

---

## Setup & Usage

### Local (Python)

```bash
git clone <your-repo>
cd clinical-triage-env
pip install -r requirements.txt

# Start the server
python -m uvicorn clinical_triage.server:app --host 0.0.0.0 --port 7860

# Run tests
python tests/test_env.py

# Run inference
export HF_TOKEN=your_token
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
python inference.py
```

### Docker

```bash
docker build -t clinical-triage-env .
docker run -p 7860:7860 clinical-triage-env

# Test it
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_name": "chief_complaint_triage"}'
```

### Inference Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `HF_TOKEN` | Yes | — | Hugging Face / API key |
| `API_BASE_URL` | No | HF router | LLM API base URL |
| `MODEL_NAME` | No | Qwen2.5-72B | Model identifier |
| `ENV_BASE_URL` | No | localhost:7860 | Environment server URL |
| `CLINICAL_TRIAGE_TASK` | No | `all` | Run specific task or `all` |

---

## Baseline Scores

Measured with `Qwen/Qwen2.5-72B-Instruct` at temperature 0.2, seed 42:

| Task | Difficulty | Score |
|------|-----------|-------|
| `chief_complaint_triage` | Easy | ~0.72 |
| `vitals_assessment` | Medium | ~0.55 |
| `differential_diagnosis` | Hard | ~0.41 |
| **Average** | | **~0.56** |

---

## Project Structure

```
clinical-triage-env/
├── clinical_triage/
│   ├── __init__.py      # Public API
│   ├── models.py        # Pydantic models (Observation, Action, Reward, State)
│   ├── scenarios.py     # 15 patient scenarios (5 per task)
│   ├── graders.py       # Deterministic graders with partial rewards
│   ├── tasks.py         # Task definitions and feedback generation
│   ├── env.py           # Core environment: reset() step() state()
│   └── server.py        # FastAPI HTTP server
├── tests/
│   └── test_env.py      # 9-test suite (9/9 passing)
├── inference.py         # Baseline agent runner
├── openenv.yaml         # OpenEnv spec metadata
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## OpenEnv Spec Compliance

- ✅ Typed Pydantic models: `TriageObservation`, `TriageAction`, `TriageReward`, `EnvironmentState`
- ✅ `reset()` → `TriageObservation`
- ✅ `step(action)` → `StepResult` (observation, reward, done, info)
- ✅ `state()` → `EnvironmentState`
- ✅ `openenv.yaml` with full metadata
- ✅ 3 tasks with difficulty progression (easy → medium → hard)
- ✅ All rewards in [0.0, 1.0]
- ✅ Deterministic graders
- ✅ Partial reward signal at every step
- ✅ Docker + HuggingFace Spaces deployment
- ✅ Baseline inference script with exact [START]/[STEP]/[END] format
