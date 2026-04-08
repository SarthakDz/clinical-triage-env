"""
Clinical Triage Environment — Patient Scenarios

Medically accurate patient cases for all three tasks.
Each scenario contains the ground-truth answers used by the graders.
"""

from __future__ import annotations
from typing import Any, Dict, List
from clinical_triage.models import (
    MedicalHistory, PatientInfo, Vitals,
)


# ─────────────────────────────────────────────
# Scenario data structure
# ─────────────────────────────────────────────

def make_scenario(
    scenario_id: str,
    patient_info: dict,
    chief_complaint: str,
    vitals: dict,
    symptoms: List[str],
    history: dict,
    # Ground truth
    expected_esi: int,
    expected_disposition: str,
    expected_category: str,
    expected_red_flags: List[str],
    expected_diagnosis: str,
    # Progressive reveal per step
    additional_info_step2: str = "",
    additional_info_step3: str = "",
    additional_info_step4: str = "",
    # Reasoning keywords for partial grading
    reasoning_keywords: List[str] = None,
) -> Dict[str, Any]:
    return {
        "scenario_id": scenario_id,
        "patient_info": PatientInfo(**patient_info),
        "chief_complaint": chief_complaint,
        "vitals": Vitals(**vitals),
        "symptoms": symptoms,
        "history": MedicalHistory(**history),
        "ground_truth": {
            "esi_level": expected_esi,
            "disposition": expected_disposition,
            "complaint_category": expected_category,
            "red_flags": expected_red_flags,
            "primary_diagnosis": expected_diagnosis,
            "reasoning_keywords": reasoning_keywords or [],
        },
        "additional_info": {
            2: additional_info_step2,
            3: additional_info_step3,
            4: additional_info_step4,
        },
    }


# ─────────────────────────────────────────────
# TASK 1 — Easy: chief_complaint_triage
# Scenario: basic vitals + chief complaint only
# Expected agent output: ESI level + category + disposition
# ─────────────────────────────────────────────

EASY_SCENARIOS: List[Dict[str, Any]] = [
    make_scenario(
        scenario_id="easy_001",
        patient_info={"age": 58, "gender": "male"},
        chief_complaint="Crushing chest pain 9/10 radiating to left arm, sweating profusely, started 30 minutes ago",
        vitals={"heart_rate": 98, "systolic_bp": 148, "diastolic_bp": 92, "spo2": 96.0, "pain_score": 9},
        symptoms=["diaphoresis", "nausea", "dyspnea", "left arm radiation"],
        history={"conditions": ["hypertension", "type 2 diabetes"], "medications": ["metformin", "amlodipine"]},
        expected_esi=1,
        expected_disposition="resuscitation",
        expected_category="cardiac",
        expected_red_flags=["chest_pain_with_radiation", "diaphoresis", "dyspnea", "cardiac_risk_factors"],
        expected_diagnosis="STEMI/ACS",
        reasoning_keywords=["myocardial", "infarction", "acs", "stemi", "cardiac", "ecg", "troponin"],
        additional_info_step2="12-lead ECG shows ST elevation in leads II, III, aVF. Troponin pending.",
    ),
    make_scenario(
        scenario_id="easy_002",
        patient_info={"age": 35, "gender": "female"},
        chief_complaint="Small cut on index finger from kitchen knife, bleeding mostly stopped, 2 cm laceration",
        vitals={"heart_rate": 76, "systolic_bp": 118, "diastolic_bp": 72, "spo2": 99.0, "pain_score": 3},
        symptoms=["minor laceration", "minimal bleeding"],
        history={"conditions": [], "medications": []},
        expected_esi=4,
        expected_disposition="urgent_care",
        expected_category="trauma",
        expected_red_flags=[],
        expected_diagnosis="minor_laceration",
        reasoning_keywords=["laceration", "minor", "wound", "suture", "closure"],
        additional_info_step2="Wound is clean, no tendon involvement visible. Neurovascular intact.",
    ),
    make_scenario(
        scenario_id="easy_003",
        patient_info={"age": 8, "gender": "male"},
        chief_complaint="Unresponsive, not breathing, found by parent at home",
        vitals={"heart_rate": None, "systolic_bp": None, "spo2": None, "gcs": 3},
        symptoms=["unresponsive", "apneic", "cyanosis"],
        history={"conditions": [], "medications": [], "allergies": []},
        expected_esi=1,
        expected_disposition="resuscitation",
        expected_category="respiratory",
        expected_red_flags=["cardiac_arrest", "apnea", "unresponsive", "cyanosis", "pediatric_emergency"],
        expected_diagnosis="cardiac_arrest",
        reasoning_keywords=["cpr", "resuscitation", "cardiac arrest", "airway", "bls", "als"],
        additional_info_step2="EMS initiated CPR en route. Last known well 10 minutes ago. No pulse on arrival.",
    ),
    make_scenario(
        scenario_id="easy_004",
        patient_info={"age": 45, "gender": "female"},
        chief_complaint="Sore throat, fever, difficulty swallowing for 3 days, came in for antibiotics",
        vitals={"heart_rate": 88, "systolic_bp": 122, "diastolic_bp": 78, "spo2": 98.0, "temperature_c": 38.3, "pain_score": 5},
        symptoms=["odynophagia", "pharyngeal erythema", "mild cervical lymphadenopathy"],
        history={"conditions": [], "medications": []},
        expected_esi=4,
        expected_disposition="urgent_care",
        expected_category="infectious",
        expected_red_flags=[],
        expected_diagnosis="pharyngitis",
        reasoning_keywords=["pharyngitis", "strep", "infection", "antibiotic", "throat"],
        additional_info_step2="Rapid strep test positive. No drooling, no trismus, uvula midline.",
    ),
    make_scenario(
        scenario_id="easy_005",
        patient_info={"age": 72, "gender": "male"},
        chief_complaint="Sudden onset worst headache of my life, started 2 hours ago",
        vitals={"heart_rate": 82, "systolic_bp": 178, "diastolic_bp": 105, "spo2": 98.0, "temperature_c": 37.1, "pain_score": 10},
        symptoms=["thunderclap headache", "neck stiffness", "photophobia", "vomiting"],
        history={"conditions": ["hypertension"], "medications": ["lisinopril"]},
        expected_esi=1,
        expected_disposition="ed_immediate",
        expected_category="neurological",
        expected_red_flags=["thunderclap_headache", "meningismus", "photophobia", "hypertension"],
        expected_diagnosis="subarachnoid_hemorrhage",
        reasoning_keywords=["subarachnoid", "hemorrhage", "sah", "bleed", "aneurysm", "ct", "lumbar"],
        additional_info_step2="CT head ordered stat. Patient's neck stiffness worsening. BP rising.",
    ),
]


# ─────────────────────────────────────────────
# TASK 2 — Medium: vitals_assessment
# Scenario: full vitals + multi-symptom presentation
# Expected: ESI + red flags (specific) + disposition
# ─────────────────────────────────────────────

MEDIUM_SCENARIOS: List[Dict[str, Any]] = [
    make_scenario(
        scenario_id="med_001",
        patient_info={"age": 67, "gender": "male"},
        chief_complaint="Confusion, fever, unable to care for self since this morning",
        vitals={"heart_rate": 118, "systolic_bp": 88, "diastolic_bp": 52, "respiratory_rate": 26, "spo2": 93.0, "temperature_c": 39.8, "gcs": 13, "pain_score": 2},
        symptoms=["altered_mental_status", "hypotension", "tachycardia", "fever", "tachypnea", "hypoxia"],
        history={"conditions": ["type 2 diabetes", "CKD stage 3"], "medications": ["insulin", "metformin"]},
        expected_esi=1,
        expected_disposition="resuscitation",
        expected_category="infectious",
        expected_red_flags=["hypotension", "tachycardia", "fever", "hypoxia", "altered_mental_status", "tachypnea", "sepsis_criteria"],
        expected_diagnosis="sepsis",
        reasoning_keywords=["sepsis", "infection", "sirs", "lactate", "blood culture", "antibiotics", "fluid", "resuscitation"],
        additional_info_step2="Lactate 4.2 mmol/L. WBC 18.4 with 85% neutrophils. Urinalysis: pyuria, bacteriuria. Creatinine elevated.",
        additional_info_step3="Blood cultures x2 drawn. IV access x2. 2L NS bolus running. Urine cultures sent.",
    ),
    make_scenario(
        scenario_id="med_002",
        patient_info={"age": 52, "gender": "female"},
        chief_complaint="Severe shortness of breath, wheezing, worse over 2 hours, history of asthma",
        vitals={"heart_rate": 112, "systolic_bp": 128, "diastolic_bp": 82, "respiratory_rate": 32, "spo2": 88.0, "temperature_c": 37.2, "pain_score": 5},
        symptoms=["wheezing", "accessory_muscle_use", "tachypnea", "hypoxia", "tripod_positioning"],
        history={"conditions": ["asthma"], "medications": ["salbutamol_PRN", "fluticasone"], "allergies": ["aspirin"]},
        expected_esi=2,
        expected_disposition="ed_immediate",
        expected_category="respiratory",
        expected_red_flags=["severe_hypoxia", "tachypnea", "accessory_muscle_use", "status_asthmaticus_risk"],
        expected_diagnosis="severe_asthma_exacerbation",
        reasoning_keywords=["asthma", "bronchospasm", "nebulizer", "salbutamol", "ipratropium", "oxygen", "steroid"],
        additional_info_step2="PEFR 35% of predicted. No air movement audible bilaterally. Pulsus paradoxus 18 mmHg.",
        additional_info_step3="Started back-to-back nebulizers + IV methylprednisolone. SpO2 improving to 93%.",
    ),
    make_scenario(
        scenario_id="med_003",
        patient_info={"age": 38, "gender": "male"},
        chief_complaint="Right-sided weakness, facial droop, slurred speech, started 45 minutes ago",
        vitals={"heart_rate": 88, "systolic_bp": 168, "diastolic_bp": 98, "respiratory_rate": 18, "spo2": 97.0, "temperature_c": 36.9, "gcs": 14},
        symptoms=["hemiplegia", "facial_droop", "dysarthria", "acute_onset"],
        history={"conditions": ["atrial_fibrillation", "hypertension"], "medications": ["warfarin", "metoprolol"]},
        expected_esi=1,
        expected_disposition="ed_immediate",
        expected_category="neurological",
        expected_red_flags=["focal_neurologic_deficit", "acute_onset", "within_thrombolysis_window", "anticoagulated_patient"],
        expected_diagnosis="ischemic_stroke",
        reasoning_keywords=["stroke", "tpa", "thrombolysis", "ct", "nihss", "anticoagulation", "afib", "embolism"],
        additional_info_step2="NIHSS score 12. INR 2.8 (on warfarin). CT head: no hemorrhage. ASPECTS 10.",
        additional_info_step3="Neurology activated. tPA contraindicated due to INR >1.7. Mechanical thrombectomy candidate.",
    ),
    make_scenario(
        scenario_id="med_004",
        patient_info={"age": 28, "gender": "female"},
        chief_complaint="Bee sting 20 minutes ago, throat closing, rash spreading all over body",
        vitals={"heart_rate": 128, "systolic_bp": 84, "diastolic_bp": 48, "respiratory_rate": 24, "spo2": 94.0, "temperature_c": 37.0},
        symptoms=["urticaria", "angioedema", "stridor", "wheezing", "hypotension", "tachycardia"],
        history={"conditions": [], "medications": [], "allergies": ["bee_sting_prior_reaction"]},
        expected_esi=1,
        expected_disposition="resuscitation",
        expected_category="toxicological",
        expected_red_flags=["anaphylaxis", "airway_compromise", "hemodynamic_instability", "stridor"],
        expected_diagnosis="anaphylaxis",
        reasoning_keywords=["anaphylaxis", "epinephrine", "adrenaline", "airway", "intubation", "antihistamine", "steroid"],
        additional_info_step2="Stridor worsening, unable to speak in full sentences. Patient extremely anxious.",
        additional_info_step3="IM epinephrine 0.5mg given. 1L NS bolus. IV antihistamines. Airway cart at bedside.",
    ),
    make_scenario(
        scenario_id="med_005",
        patient_info={"age": 62, "gender": "female"},
        chief_complaint="Dull lower back pain, pain with urination, frequency for 2 days, came in for checkup",
        vitals={"heart_rate": 82, "systolic_bp": 124, "diastolic_bp": 76, "respiratory_rate": 16, "spo2": 99.0, "temperature_c": 37.6, "pain_score": 4},
        symptoms=["dysuria", "urinary_frequency", "mild_lower_back_pain"],
        history={"conditions": ["hypertension"], "medications": ["amlodipine"]},
        expected_esi=4,
        expected_disposition="urgent_care",
        expected_category="infectious",
        expected_red_flags=[],
        expected_diagnosis="urinary_tract_infection",
        reasoning_keywords=["uti", "urinary", "antibiotic", "culture", "cystitis"],
        additional_info_step2="Urinalysis: positive nitrites, leukocyte esterase. No flank tenderness, no fever.",
        additional_info_step3="Urine culture sent. Started empiric trimethoprim/sulfamethoxazole.",
    ),
]


# ─────────────────────────────────────────────
# TASK 3 — Hard: differential_diagnosis
# Scenario: complex multi-system presentation
# Expected: full clinical workup — ESI + diagnosis + red flags + disposition + reasoning
# ─────────────────────────────────────────────

HARD_SCENARIOS: List[Dict[str, Any]] = [
    make_scenario(
        scenario_id="hard_001",
        patient_info={"age": 34, "gender": "female", "weight_kg": 68},
        chief_complaint="Sudden onset sharp chest pain, worse with breathing, right leg swelling after long flight",
        vitals={"heart_rate": 118, "systolic_bp": 105, "diastolic_bp": 68, "respiratory_rate": 26, "spo2": 91.0, "temperature_c": 37.4, "pain_score": 7},
        symptoms=["pleuritic_chest_pain", "dyspnea", "right_leg_edema", "right_leg_pain", "tachycardia", "hypoxia"],
        history={"conditions": [], "medications": ["oral_contraceptives"], "allergies": []},
        expected_esi=1,
        expected_disposition="ed_immediate",
        expected_category="respiratory",
        expected_red_flags=["hypoxia", "tachycardia", "hemodynamic_compromise", "massive_PE_risk", "dvt_risk_factors"],
        expected_diagnosis="pulmonary_embolism",
        reasoning_keywords=["pulmonary embolism", "pe", "dvt", "ctpa", "heparin", "wells score", "anticoagulation", "oral contraceptive", "immobilization"],
        additional_info_step2="D-dimer >10,000 ng/mL. ECG: sinus tachycardia, S1Q3T3 pattern. Wells PE score: 7.5 (high probability).",
        additional_info_step3="CTPA: large bilateral pulmonary emboli. RV/LV ratio 1.3. Troponin mildly elevated.",
        additional_info_step4="Hematology and IR consulted. Systemic thrombolysis vs catheter-directed therapy discussion ongoing.",
    ),
    make_scenario(
        scenario_id="hard_002",
        patient_info={"age": 55, "gender": "male", "weight_kg": 92},
        chief_complaint="Epigastric pain radiating to back, severe nausea, vomiting, alcohol use history",
        vitals={"heart_rate": 108, "systolic_bp": 96, "diastolic_bp": 58, "respiratory_rate": 22, "spo2": 95.0, "temperature_c": 38.2, "pain_score": 9},
        symptoms=["epigastric_pain", "radiation_to_back", "nausea", "vomiting", "abdominal_guarding", "jaundice_mild"],
        history={"conditions": ["chronic_alcohol_use", "cholelithiasis"], "medications": [], "allergies": []},
        expected_esi=2,
        expected_disposition="ed_standard",
        expected_category="gi",
        expected_red_flags=["hypotension", "tachycardia", "fever", "peritoneal_signs", "severe_pancreatitis_criteria"],
        expected_diagnosis="acute_pancreatitis",
        reasoning_keywords=["pancreatitis", "lipase", "amylase", "ct abdomen", "ranson", "fluid resuscitation", "npo", "alcohol"],
        additional_info_step2="Lipase 4,200 U/L (normal <60). Amylase 1,850 U/L. AST/ALT mildly elevated. WBC 16.2.",
        additional_info_step3="CT abdomen: pancreatic edema, peripancreatic fat stranding, no necrosis. Ranson score 4.",
        additional_info_step4="Aggressive IV fluids, bowel rest, pain control, GI consult. ICU admission considered due to Ranson ≥3.",
    ),
    make_scenario(
        scenario_id="hard_003",
        patient_info={"age": 22, "gender": "female", "weight_kg": 58},
        chief_complaint="Lower abdominal pain, missed period, positive home pregnancy test, vaginal spotting",
        vitals={"heart_rate": 122, "systolic_bp": 92, "diastolic_bp": 56, "respiratory_rate": 20, "spo2": 98.0, "temperature_c": 37.1, "pain_score": 8},
        symptoms=["lower_abdominal_pain", "vaginal_bleeding", "tachycardia", "hypotension", "shoulder_tip_pain"],
        history={"conditions": [], "medications": [], "allergies": []},
        expected_esi=1,
        expected_disposition="resuscitation",
        expected_category="obstetric",
        expected_red_flags=["hemodynamic_instability", "ectopic_pregnancy_risk", "hemorrhage", "shoulder_tip_pain_diaphragm_irritation"],
        expected_diagnosis="ectopic_pregnancy",
        reasoning_keywords=["ectopic", "pregnancy", "beta hcg", "ultrasound", "ob/gyn", "surgery", "hemorrhage", "rupture"],
        additional_info_step2="Quantitative beta-hCG: 3,200 mIU/mL. FAST exam: free fluid in abdomen/pelvis. No IUP on bedside US.",
        additional_info_step3="OB/GYN emergency consult activated. 2 large-bore IVs. Type and crossmatch. OR being prepared.",
        additional_info_step4="Ruptured ectopic confirmed intraoperatively. 800mL hemoperitoneum. Successful laparoscopic right salpingectomy.",
    ),
    make_scenario(
        scenario_id="hard_004",
        patient_info={"age": 68, "gender": "male", "weight_kg": 84},
        chief_complaint="Sudden severe tearing chest and back pain, hypertension history, 10/10 severity",
        vitals={"heart_rate": 102, "systolic_bp": 188, "diastolic_bp": 112, "respiratory_rate": 20, "spo2": 96.0, "pain_score": 10},
        symptoms=["tearing_chest_pain", "radiation_to_back", "pulse_differential", "hypertension", "diaphoresis"],
        history={"conditions": ["hypertension", "bicuspid_aortic_valve"], "medications": ["losartan", "atenolol"]},
        expected_esi=1,
        expected_disposition="resuscitation",
        expected_category="cardiac",
        expected_red_flags=["aortic_dissection_risk", "severe_hypertension", "pulse_differential", "tearing_pain_quality"],
        expected_diagnosis="aortic_dissection",
        reasoning_keywords=["aortic dissection", "aorta", "ct angiography", "cta", "blood pressure control", "esmolol", "surgery", "type a", "type b"],
        additional_info_step2="BP: Right arm 188/112, Left arm 142/88 — pulse differential present. CXR: widened mediastinum.",
        additional_info_step3="CTA chest/abdomen: Type A aortic dissection, intimal flap from aortic root to diaphragm.",
        additional_info_step4="Cardiothoracic surgery activated. Transferred to OR for emergency surgical repair. ICU post-op.",
    ),
    make_scenario(
        scenario_id="hard_005",
        patient_info={"age": 45, "gender": "male", "weight_kg": 78},
        chief_complaint="Confusion, productive cough, fever for 4 days, wife says he seems very sick",
        vitals={"heart_rate": 114, "systolic_bp": 94, "diastolic_bp": 60, "respiratory_rate": 28, "spo2": 89.0, "temperature_c": 40.1, "gcs": 13},
        symptoms=["altered_mental_status", "productive_cough", "fever", "hypoxia", "tachypnea", "hypotension"],
        history={"conditions": ["type 2 diabetes", "immunosuppressed_transplant"], "medications": ["tacrolimus", "prednisone", "metformin"]},
        expected_esi=1,
        expected_disposition="resuscitation",
        expected_category="respiratory",
        expected_red_flags=["severe_hypoxia", "altered_mental_status", "hemodynamic_instability", "immunocompromised", "septic_shock_risk"],
        expected_diagnosis="severe_pneumonia_sepsis",
        reasoning_keywords=["pneumonia", "sepsis", "immunocompromised", "broad spectrum", "antibiotics", "icu", "intubation", "culture", "lactate"],
        additional_info_step2="CXR: bilateral patchy infiltrates. Lactate 3.8. WBC 22.5. Procalcitonin elevated. Blood cultures x2 drawn.",
        additional_info_step3="CURB-65 score 4. PaO2/FiO2 ratio 110 (severe ARDS criteria). ICU team at bedside.",
        additional_info_step4="Intubated for respiratory failure. Broad-spectrum antibiotics + antifungals given. Pulmonology/ID consult.",
    ),
]


# ─────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────

SCENARIOS: Dict[str, List[Dict[str, Any]]] = {
    "chief_complaint_triage": EASY_SCENARIOS,
    "vitals_assessment": MEDIUM_SCENARIOS,
    "differential_diagnosis": HARD_SCENARIOS,
}
