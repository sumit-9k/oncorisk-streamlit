"""
OncoRisk core engine - pure Python port of the Next.js risk engine.

Models: lung.json (standardized logistic regression), cervical.json (random
forest with compact trees). Breast cancer uses a transparent educational
checklist. No third-party dependencies - only the Python standard library.
"""

import json
import math
import os

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def _load(name):
    with open(os.path.join(MODELS_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


LUNG_MODEL = _load("lung.json")
CERVICAL_MODEL = _load("cervical.json")

# --------------------------------------------------------------------------- #
# Input schema
# --------------------------------------------------------------------------- #


def default_input():
    """The neutral default assessment input (mirrors AssessmentInput in TS)."""
    return {
        "age": 40,
        "sex": "female",
        "heightCm": None,
        "weightKg": None,
        "familyCancerHistory": "none",
        "smokingStatus": "never",
        "cigarettesPerDay": None,
        "smokeYears": None,
        "quitYears": None,
        "alcoholPerWeek": "none",
        "exercisePerWeek": "moderate",
        "lung": {
            "yellowFingers": False,
            "anxiety": False,
            "peerPressure": False,
            "chronicDisease": False,
            "fatigue": False,
            "allergy": False,
            "wheezing": False,
            "coughing": False,
            "shortnessOfBreath": False,
            "swallowingDifficulty": False,
            "chestPain": False,
        },
        "cervical": None,
        "breast": None,
    }


def default_cervical():
    return {
        "sexualPartners": 1,
        "firstIntercourseAge": 20,
        "pregnancies": 0,
        "hormonalContraceptives": False,
        "hormonalContraceptivesYears": 0,
        "iud": False,
        "iudYears": 0,
        "stdsHistory": False,
        "stdsCount": 0,
        "hpv": False,
    }


def default_breast():
    return {
        "familyHistory": "none",
        "knownBrca": False,
        "priorBiopsy": False,
        "chestRadiation": False,
        "denseBreasts": False,
        "menarcheAge": None,
        "menopause": "pre",
        "firstBirth": "na",
        "breastfeeding": "none",
        "hormoneTherapy": False,
    }


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #


def logistic_predict(m, values):
    """Standardized logistic regression: returns P(class=1)."""
    z = m["intercept"]
    for i, c in enumerate(m["coefficients"]):
        z += c * ((values[i] - m["means"][i]) / m["stds"][i])
    return 1.0 / (1.0 + math.exp(-z))


def logistic_contributions(m, values):
    """Per-feature log-odds contributions of a standardized logistic model."""
    return [
        {
            "key": k,
            "contribution": m["coefficients"][i]
            * ((values[i] - m["means"][i]) / m["stds"][i]),
            "value": values[i],
        }
        for i, k in enumerate(m["featureKeys"])
    ]


def _walk_tree(node, values):
    if node[0] == -1:
        return node[1]
    if values[node[0]] <= node[1]:
        return _walk_tree(node[2], values)
    return _walk_tree(node[3], values)


def forest_predict(m, values):
    """Random forest: average positive-class probability across trees."""
    return sum(_walk_tree(t, values) for t in m["trees"]) / len(m["trees"])


def level_from_probability(p, bands):
    """bands = [moderate threshold, elevated threshold, high threshold]."""
    if p >= bands[2]:
        return "high"
    if p >= bands[1]:
        return "elevated"
    if p >= bands[0]:
        return "moderate"
    return "low"


LEVEL_LABELS = {
    "low": "Low",
    "moderate": "Moderate",
    "elevated": "Elevated",
    "high": "High",
}

# --------------------------------------------------------------------------- #
# Feature vectors
# --------------------------------------------------------------------------- #

LUNG_FEATURE_LABELS = {
    "gender": "Male sex",
    "age": "Age",
    "smoking": "Smoking history",
    "yellowFingers": "Yellow fingers",
    "anxiety": "Frequent anxiety",
    "peerPressure": "Peer pressure to smoke",
    "chronicDisease": "Chronic condition",
    "fatigue": "Persistent fatigue",
    "allergy": "Allergies",
    "wheezing": "Wheezing",
    "alcohol": "Alcohol consumption",
    "coughing": "Persistent cough",
    "shortnessOfBreath": "Shortness of breath",
    "swallowingDifficulty": "Difficulty swallowing",
    "chestPain": "Chest pain",
}


def _lung_vector(i):
    L = i["lung"]
    raw = {
        "gender": 1 if i["sex"] == "male" else 0,
        "age": i["age"],
        "smoking": 0 if i["smokingStatus"] == "never" else 1,
        "yellowFingers": int(L["yellowFingers"]),
        "anxiety": int(L["anxiety"]),
        "peerPressure": int(L["peerPressure"]),
        "chronicDisease": int(L["chronicDisease"]),
        "fatigue": int(L["fatigue"]),
        "allergy": int(L["allergy"]),
        "wheezing": int(L["wheezing"]),
        "alcohol": 0 if i["alcoholPerWeek"] == "none" else 1,
        "coughing": int(L["coughing"]),
        "shortnessOfBreath": int(L["shortnessOfBreath"]),
        "swallowingDifficulty": int(L["swallowingDifficulty"]),
        "chestPain": int(L["chestPain"]),
    }
    keys = LUNG_MODEL["featureKeys"]
    defaults = LUNG_MODEL["defaults"]
    return [raw.get(k, defaults[idx]) for idx, k in enumerate(keys)]


def _cervical_vector(i):
    C = i["cervical"]
    raw = {
        "age": i["age"],
        "sexualPartners": C["sexualPartners"],
        "firstIntercourseAge": C["firstIntercourseAge"],
        "pregnancies": C["pregnancies"],
        "smokes": 0 if i["smokingStatus"] == "never" else 1,
        "smokesYears": i.get("smokeYears") or 0,
        "hormonalContraceptives": int(C["hormonalContraceptives"]),
        "hormonalContraceptivesYears": C["hormonalContraceptivesYears"]
        if C["hormonalContraceptives"]
        else 0,
        "iud": int(C["iud"]),
        "iudYears": C["iudYears"] if C["iud"] else 0,
        "stdsHistory": int(C["stdsHistory"]),
        "stdsCount": C["stdsCount"] if C["stdsHistory"] else 0,
        "hpv": int(C["hpv"]),
    }
    keys = CERVICAL_MODEL["featureKeys"]
    defaults = CERVICAL_MODEL["defaults"]
    return [raw.get(k, defaults[idx]) for idx, k in enumerate(keys)]


# --------------------------------------------------------------------------- #
# Per-cancer results
# --------------------------------------------------------------------------- #


def _lung_result(i):
    values = _lung_vector(i)
    p = logistic_predict(LUNG_MODEL, values)
    level = level_from_probability(p, [0.1, 0.4, 0.7])

    contribs = [
        c
        for c in logistic_contributions(LUNG_MODEL, values)
        if c["key"] != "gender" and abs(c["contribution"]) > 0.03
    ]
    contribs.sort(key=lambda c: abs(c["contribution"]), reverse=True)

    ups = [c for c in contribs if c["contribution"] > 0][:6]
    downs = [c for c in contribs if c["contribution"] < 0][:2]
    shown = ups + downs
    max_abs = max([abs(c["contribution"]) for c in shown] + [0.0001])

    factors = [
        {
            "label": LUNG_FEATURE_LABELS.get(c["key"], c["key"]),
            "direction": "up" if c["contribution"] > 0 else "down",
            "weight": min(1.0, abs(c["contribution"]) / max_abs),
            "note": f"{i['age']} years" if c["key"] == "age" else None,
        }
        for c in shown
    ]

    interpretations = {
        "low": "Your profile shows few lung-cancer-related signs in this model - most indicators you reported are absent or mild.",
        "moderate": "Some factors in your profile resemble cancer-positive patients from the training survey. Worth keeping an eye on.",
        "elevated": "Several reported symptoms and risk factors drive a clearly raised score. A medical check-up is worthwhile.",
        "high": "Your profile strongly resembles cancer-positive respondents in the training survey. Please book a doctor's appointment about your symptoms.",
    }

    return {
        "id": "lung",
        "title": "Lung Cancer",
        "modelType": "logistic",
        "probability": p,
        "level": level,
        "levelLabel": LEVEL_LABELS[level],
        "interpretation": interpretations[level],
        "factors": factors,
        "dataset": LUNG_MODEL["dataset"],
        "metrics": LUNG_MODEL["metrics"],
        "modelNote": "Trained on a hospital survey in which 87% of respondents had lung cancer - treat the score as a screening indication relative to that population, not an absolute probability.",
    }


def _cervical_result(i):
    values = _cervical_vector(i)
    p = forest_predict(CERVICAL_MODEL, values)
    level = level_from_probability(p, [0.04, 0.1, 0.2])

    C = i["cervical"]
    imp = {
        k: CERVICAL_MODEL["importances"][idx]
        for idx, k in enumerate(CERVICAL_MODEL["featureKeys"])
    }
    max_imp = max(list(imp.values()) + [0.0001])
    smoke_years = i.get("smokeYears") or 0

    factors = []
    if C["hpv"]:
        factors.append({"label": "HPV infection", "direction": "up", "weight": 1.0, "note": "cause of ~95% of cases"})
    if C["stdsHistory"]:
        factors.append({"label": "History of STIs", "direction": "up", "weight": imp["stdsHistory"] / max_imp, "note": None})
    if C["firstIntercourseAge"] < 17:
        factors.append({"label": "First intercourse before 17", "direction": "up", "weight": imp["firstIntercourseAge"] / max_imp, "note": None})
    if C["sexualPartners"] >= 5:
        factors.append({"label": "5+ lifetime sexual partners", "direction": "up", "weight": imp["sexualPartners"] / max_imp, "note": None})
    if C["hormonalContraceptives"] and C["hormonalContraceptivesYears"] >= 5:
        factors.append({"label": "5+ years of hormonal contraceptives", "direction": "up", "weight": imp["hormonalContraceptivesYears"] / max_imp, "note": None})
    if i["smokingStatus"] != "never" and smoke_years >= 5:
        factors.append({"label": "Smoking history", "direction": "up", "weight": imp["smokesYears"] / max_imp, "note": f"{smoke_years} years"})
    if C["pregnancies"] >= 5:
        factors.append({"label": "Five or more pregnancies", "direction": "up", "weight": imp["pregnancies"] / max_imp, "note": None})
    if i["age"] >= 35:
        factors.append({"label": "Age 35+", "direction": "up", "weight": imp["age"] / max_imp, "note": f"{i['age']} years"})
    if C["iud"]:
        factors.append({"label": "IUD use", "direction": "down", "weight": 0.5, "note": "linked to lower risk"})

    interpretations = {
        "low": "Few cervical-cancer risk indicators are present. Keep up with routine screening as recommended for your age.",
        "moderate": "Some risk indicators are present. Regular Pap/HPV screening is especially important for you.",
        "elevated": "Multiple risk indicators are present. Discuss your screening plan with a gynecologist.",
        "high": "A strong combination of risk indicators. Please consult a gynecologist promptly about Pap/HPV testing and next steps.",
    }

    return {
        "id": "cervical",
        "title": "Cervical Cancer",
        "modelType": "forest",
        "probability": p,
        "level": level,
        "levelLabel": LEVEL_LABELS[level],
        "interpretation": interpretations[level],
        "factors": factors,
        "dataset": CERVICAL_MODEL["dataset"],
        "metrics": CERVICAL_MODEL["metrics"],
        "modelNote": "The model's discriminative power is moderate (AUC 0.67) - use it as an educational indicator, not a diagnosis. HPV vaccination and regular screening remain the key protective steps.",
    }


_BREAST_RULES = [
    ("Age 70+", 5, lambda i, bmi: i["age"] >= 70, None),
    ("Age 60-69", 4, lambda i, bmi: 60 <= i["age"] < 70, None),
    ("Age 50-59", 3, lambda i, bmi: 50 <= i["age"] < 60, None),
    ("Age 40-49", 2, lambda i, bmi: 40 <= i["age"] < 50, None),
    ("Age 30-39", 1, lambda i, bmi: 30 <= i["age"] < 40, None),
    ("Two or more close relatives with breast cancer", 5, lambda i, bmi: i["breast"]["familyHistory"] == "multiple", "consider genetic counseling"),
    ("One close relative with breast cancer", 3, lambda i, bmi: i["breast"]["familyHistory"] == "one", None),
    ("Known BRCA1/BRCA2 mutation in the family", 5, lambda i, bmi: i["breast"]["knownBrca"], "genetic counseling advised"),
    ("Previous biopsy with atypical hyperplasia or LCIS", 4, lambda i, bmi: i["breast"]["priorBiopsy"], None),
    ("Radiation therapy to the chest before age 30", 4, lambda i, bmi: i["breast"]["chestRadiation"], None),
    ("Dense breast tissue (from a past mammogram)", 2, lambda i, bmi: i["breast"]["denseBreasts"], None),
    ("Periods started before age 13", 1, lambda i, bmi: i["breast"].get("menarcheAge") is not None and i["breast"]["menarcheAge"] < 13, None),
    ("Menopause after age 55", 1, lambda i, bmi: i["breast"]["menopause"] == "gt55", None),
    ("First child after 30, or no children", 1, lambda i, bmi: i["breast"]["firstBirth"] in ("gte30", "na"), None),
    ("Combined hormone replacement therapy", 2, lambda i, bmi: i["breast"]["hormoneTherapy"], None),
    ("Regular alcohol consumption", 1, lambda i, bmi: i["alcoholPerWeek"] == "regular", None),
    (
        "Obesity after menopause (BMI 30+)",
        1,
        lambda i, bmi: (bmi or 0) >= 30
        and (
            i["age"] >= 50
            or i["breast"]["menopause"] in ("lt45", "45-55", "gt55")
        ),
        None,
    ),
]


def _breast_result(i, bmi=None):
    B = i["breast"]
    triggered = [(label, pts, note) for label, pts, test, note in _BREAST_RULES if test(i, bmi)]
    score = sum(pts for _, pts, _ in triggered)

    protective = None
    if B["breastfeeding"] == "gte12":
        score = max(0, score - 1)
        protective = {"label": "Breastfed 12+ months in total", "direction": "down", "weight": 0.6, "note": "modestly protective"}

    level = "high" if score >= 12 else "elevated" if score >= 8 else "moderate" if score >= 4 else "low"
    if (B["knownBrca"] or B["familyHistory"] == "multiple") and level != "high":
        level = "elevated"

    max_points = 35
    factors = [
        {"label": label, "direction": "up", "weight": min(1.0, pts / 5.0), "note": note}
        for label, pts, note in triggered
    ]
    if protective:
        factors.append(protective)
    factors = factors[:8]

    level_names = {
        "low": "Average profile",
        "moderate": "Moderately increased",
        "elevated": "Elevated",
        "high": "High",
    }
    interpretations = {
        "low": "Your reported factors are the ones typical for your age group. Stay current with routine screening.",
        "moderate": "You report several established risk factors. Regular mammographic screening is especially worth prioritizing.",
        "elevated": "A meaningful number of established risk factors. Discuss a personalized screening plan with your doctor.",
        "high": "A strong combination of established risk factors, including factors that warrant specialist advice (e.g., genetic counseling).",
    }

    return {
        "id": "breast",
        "title": "Breast Cancer",
        "modelType": "checklist",
        "score": score,
        "maxScore": max_points,
        "level": level,
        "levelLabel": level_names[level],
        "interpretation": interpretations[level],
        "factors": factors,
        "modelNote": "Educational checklist based on established epidemiological risk factors (NCI / American Cancer Society educational material) - not a validated probability model such as the Gail or BCRA tools.",
    }


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def run_assessment(i):
    """Run the full assessment. Returns {results, bmi, packYears}."""
    results = [_lung_result(i)]
    if i["sex"] == "female":
        if i.get("cervical"):
            results.append(_cervical_result(i))
        if i.get("breast"):
            results.append(_breast_result(i, _compute_bmi(i)))

    pack_years = None
    if i["smokingStatus"] != "never":
        if i.get("cigarettesPerDay") and i.get("smokeYears"):
            pack_years = round((i["cigarettesPerDay"] / 20.0) * i["smokeYears"], 1)
    else:
        pack_years = 0

    return {
        "results": results,
        "bmi": _compute_bmi(i),
        "packYears": pack_years,
    }


def _compute_bmi(i):
    if i.get("heightCm") and i.get("weightKg") and i["heightCm"] > 80:
        h = i["heightCm"] / 100.0
        return round(i["weightKg"] / (h * h), 1)
    return None


# --------------------------------------------------------------------------- #
# Suggestions ("what to do next")
# --------------------------------------------------------------------------- #


def build_suggestions(i, results, bmi=None):
    """Personalized next-step guidance (USPSTF / ACS / WHO framing)."""
    s = []
    female = i["sex"] == "female"
    lung = next((r for r in results if r["id"] == "lung"), None)
    cervical = next((r for r in results if r["id"] == "cervical"), None)
    breast = next((r for r in results if r["id"] == "breast"), None)

    def add(sid, category, priority, title, detail, applies):
        s.append({"id": sid, "category": category, "priority": priority, "title": title, "detail": detail, "appliesTo": applies})

    if lung and lung["level"] in ("elevated", "high"):
        add(
            "lung-followup", "followup", "high",
            "Book a doctor's visit about your respiratory symptoms",
            "Your lung screening score is raised. A clinician can examine you and decide whether imaging (chest X-ray or low-dose CT) is appropriate. If you ever cough up blood, lose weight without trying, or become breathless at rest, seek care urgently.",
            "lung",
        )

    if cervical and cervical["level"] != "low":
        add(
            "cervical-followup", "followup", "high" if cervical["level"] == "high" else "medium",
            "Discuss cervical screening with a gynecologist",
            "Your profile includes cervical-cancer risk indicators. If you have not had a Pap test or HPV test in the last 3 years, book one - early changes are highly treatable. If you have ever tested positive for HPV, ask about the recommended follow-up schedule.",
            "cervical",
        )

    if breast and breast["level"] in ("elevated", "high"):
        add(
            "breast-followup", "followup", "high",
            "Ask about a personalized breast screening plan",
            "With your combination of risk factors, guidelines support discussing earlier or more frequent mammography (and in some cases MRI) with your doctor. If a close relative had breast or ovarian cancer, or a BRCA mutation runs in your family, ask for a referral to genetic counseling.",
            "breast",
        )

    if 45 <= i["age"] <= 75:
        add(
            "colorectal", "screening", "high" if i["age"] >= 50 else "medium",
            "Stay on schedule with colorectal cancer screening",
            "Major guidelines (e.g., USPSTF) recommend screening from age 45 to 75 - typically a colonoscopy every 10 years or a stool-based test (FIT) every year. If you have a family history of colorectal cancer, screening may start earlier; tell your doctor.",
            "general",
        )

    if female and 40 <= i["age"] <= 74:
        add(
            "mammogram", "screening", "high",
            "Keep up with mammograms",
            "Guidelines such as USPSTF (2024) recommend a screening mammogram every 2 years for women aged 40-74. If you have elevated risk factors (see your breast profile), your doctor may advise starting earlier or adding MRI.",
            "breast",
        )

    if female and 21 <= i["age"] <= 65:
        add(
            "cervical-screening", "screening", "high",
            "Cervical screening on schedule",
            "Ages 21-29: Pap test every 3 years. Ages 30-65: HPV test every 5 years, co-testing every 5 years, or Pap every 3 years (USPSTF). Screening finds pre-cancerous changes long before symptoms appear - this is the single most effective prevention step.",
            "cervical",
        )

    pack_years_raw = 0
    if i.get("cigarettesPerDay") and i.get("smokeYears"):
        pack_years_raw = (i["cigarettesPerDay"] / 20.0) * i["smokeYears"]
    quit_years = i.get("quitYears")
    recent_smoker = i["smokingStatus"] == "current" or (
        i["smokingStatus"] == "former" and (quit_years if quit_years is not None else 99) <= 15
    )
    if 50 <= i["age"] <= 80 and pack_years_raw >= 20 and recent_smoker:
        add(
            "ldct", "screening", "high",
            "Ask your doctor about annual lung cancer screening (low-dose CT)",
            "You meet the typical criteria for lung screening (ages 50-80 with a 20+ pack-year smoking history, currently smoking or quit within 15 years - USPSTF 2021). Low-dose CT can find lung cancer early, when it is most treatable.",
            "lung",
        )

    if not female and 55 <= i["age"] <= 69:
        add(
            "prostate", "screening", "low",
            "Consider discussing PSA testing for prostate cancer",
            "For men 55-69, guidelines recommend an individual conversation with your doctor about the benefits and harms of the PSA blood test (USPSTF grade C). If Black or with a family history of prostate cancer, start the conversation around 45-50.",
            "general",
        )

    if i["age"] <= 26:
        add(
            "hpv-vaccine", "screening", "medium",
            "HPV vaccination",
            "The HPV vaccine is most effective before age 17, but catch-up vaccination is recommended up to 26 and can be discussed with a doctor up to 45. It prevents the infections that cause most cervical cancers and lowers risk of several other cancers (throat, anal, penile) in both women and men.",
            "cervical",
        )

    if i["smokingStatus"] == "current":
        add(
            "quit-smoking", "lifestyle", "high",
            "Quitting smoking is the single most powerful change you can make",
            "Smoking causes about 85-90% of lung cancers and raises risk for 15+ other cancers (WHO). Risk falls quickly after quitting - lung cancer risk drops by roughly half within 10 years. Use quitlines, nicotine replacement or prescription aids; most attempts take several tries.",
            "lung",
        )

    if i["alcoholPerWeek"] == "regular":
        add(
            "alcohol", "lifestyle", "medium",
            "Cut back on alcohol",
            "WHO states there is no safe level of alcohol for cancer risk. Regular drinking raises risk of breast, liver, esophageal and colorectal cancers. Less is better; none is best.",
            "general",
        )

    bmi_cat = None
    if bmi is not None:
        bmi_cat = "Underweight" if bmi < 18.5 else "Healthy" if bmi < 25 else "Overweight" if bmi < 30 else "Obese"
    if bmi_cat in ("Overweight", "Obese"):
        add(
            "weight", "lifestyle", "medium",
            "Work toward a healthy weight",
            "Excess body fat is linked to at least 13 cancers (IARC), including breast (after menopause), colorectal and liver. Even 5-10% weight loss measurably improves metabolic health.",
            "general",
        )

    add(
        "warning-signs", "info", "low",
        "Know the general warning signs of cancer",
        "See a doctor about any symptom that persists more than 2-3 weeks: unexplained weight loss, a new or growing lump, any unusual bleeding, a sore that does not heal, or a cough that will not go away. Early-stage cancer is often silent - that is why age-appropriate screening matters even when you feel well.",
        "general",
    )

    if i["exercisePerWeek"] != "high":
        add(
            "exercise", "lifestyle", "medium",
            "Aim for 150 minutes of moderate activity per week",
            "WHO recommends 150-300 minutes of moderate activity (brisk walking counts) weekly. Regular activity is associated with lower risk of colorectal, breast and lung cancers.",
            "general",
        )

    if i["familyCancerHistory"] == "yes":
        add(
            "family-history", "followup", "medium",
            "Tell your doctor about your family's cancer history",
            "One or more first-degree relatives with cancer can qualify you for earlier or more frequent screening for several cancer types. Bring a written list of who had which cancer and at what age to your next appointment.",
            "general",
        )

    order = {"high": 0, "medium": 1, "low": 2}
    s.sort(key=lambda x: order[x["priority"]])
    return s
