"""
OncoRisk - Multi-Cancer Risk Assessment (Streamlit edition).

Educational tool: estimates lung, cervical and breast cancer risk profiles
from tabular questionnaire data and suggests concrete next steps.
Not a medical device and not a diagnosis.
"""

import streamlit as st
import pandas as pd

import oncorisk_core as core

st.set_page_config(
    page_title="OncoRisk - Multi-Cancer Risk Assessment",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------- styling ---------------------------------- #

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1080px;}
      .or-hero {
        background: linear-gradient(120deg, #0f766e 0%, #0d9488 55%, #059669 100%);
        border-radius: 14px; padding: 1.5rem 1.9rem; color: #ffffff; margin-bottom: 1.2rem;
      }
      .or-hero h1 {color: #ffffff; font-size: 1.9rem; margin: 0 0 0.35rem 0;}
      .or-hero p {color: #d1fae5; font-size: 0.98rem; margin: 0;}
      .or-badge {
        display: inline-block; padding: 0.16rem 0.7rem; border-radius: 999px;
        font-weight: 700; font-size: 0.82rem; letter-spacing: 0.02em; color: #ffffff;
      }
      .or-low {background: #16a34a;} .or-moderate {background: #ca8a04;}
      .or-elevated {background: #ea580c;} .or-high {background: #dc2626;}
      .or-card {
        border: 1px solid #e2e8f0; border-radius: 12px; padding: 1.1rem 1.3rem;
        margin-bottom: 1rem; background: #ffffff;
      }
      .or-note {color: #64748b; font-size: 0.83rem; line-height: 1.5;}
      footer {visibility: hidden;} .stDeployButton {display: none;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="or-hero">
      <h1>OncoRisk</h1>
      <p>A free educational tool: check your lung, cervical and breast cancer risk profile in
      about 2 minutes, see which factors matter, and get personalized next-step suggestions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    ":gray[**Educational screening awareness tool - not a medical diagnosis.** "
    "In an emergency, call your local emergency number now.]"
)

# ------------------------------ sidebar ----------------------------------- #

st.sidebar.title("Your profile")

with st.sidebar.expander("About you", expanded=True):
    age = st.slider("Age", 18, 100, 40, help="Used for all three cancer models")
    sex = st.radio("Sex at birth", ["female", "male"], horizontal=True,
                   help="Determines which cancer assessments apply")
    col_h, col_w = st.columns(2)
    height_cm = col_h.number_input("Height (cm)", 0, 230, 0, step=1,
                                   help="0 = prefer not to say")
    weight_kg = col_w.number_input("Weight (kg)", 0, 250, 0, step=1,
                                   help="0 = prefer not to say")
    family_history = st.radio(
        "Has any close relative (parent, sibling, child) had cancer?",
        ["none", "yes"], horizontal=True, format_func=lambda v: "No / not sure" if v == "none" else "Yes",
    )

with st.sidebar.expander("Lifestyle", expanded=True):
    smoking_status = st.selectbox(
        "Smoking status", ["never", "former", "current"],
        format_func=lambda v: {"never": "Never smoked", "former": "Former smoker",
                               "current": "Current smoker"}[v],
    )
    cigarettes_per_day = 0
    smoke_years = 0
    quit_years = None
    if smoking_status in ("former", "current"):
        cigarettes_per_day = st.slider("Cigarettes per day (on average)", 0, 60, 20)
        smoke_years = st.slider("Years of smoking", 0, 70, 10)
    if smoking_status == "former":
        quit_years = st.slider("Years since you quit", 0, 60, 5)
    alcohol = st.selectbox(
        "Alcohol consumption", ["none", "occasional", "regular"],
        format_func=lambda v: {"none": "None", "occasional": "Occasional (a few drinks/month)",
                               "regular": "Regular (several drinks/week)"}[v],
    )
    exercise = st.selectbox(
        "Physical activity per week", ["low", "moderate", "high"],
        format_func=lambda v: {"low": "Low (rarely)", "moderate": "Moderate (1-3 sessions)",
                               "high": "High (4+ sessions)"}[v],
    )

st.sidebar.markdown("### Lung symptoms")
st.sidebar.caption("Check everything that applies to you now or in recent weeks.")
lung_flags = {}
_lung_cols = st.sidebar.columns(2)
_lung_items = [
    ("coughing", "Persistent cough"),
    ("shortnessOfBreath", "Shortness of breath"),
    ("wheezing", "Wheezing"),
    ("chestPain", "Chest pain"),
    ("fatigue", "Persistent fatigue"),
    ("swallowingDifficulty", "Difficulty swallowing"),
    ("chronicDisease", "Chronic condition"),
    ("yellowFingers", "Yellow fingers"),
    ("allergy", "Allergies"),
    ("anxiety", "Frequent anxiety"),
]
for idx, (key, label) in enumerate(_lung_items):
    with _lung_cols[idx % 2]:
        lung_flags[key] = st.checkbox(label, key=f"lung_{key}")

st.sidebar.markdown("---")
st.sidebar.caption(
    "OncoRisk is an educational tool built on public datasets. "
    "It cannot diagnose cancer - always consult a healthcare professional."
)

# --------------------- female-only sections in main area ------------------- #

if sex == "female":
    with st.expander("Cervical cancer risk factors (optional)", expanded=False):
        st.caption("These questions mirror the UCI Cervical Cancer Risk Factors dataset. "
                   "Everything stays in your browser session.")
        include_cervical = st.checkbox("Include cervical assessment", value=True)
        if include_cervical:
            c1, c2, c3 = st.columns(3)
            sexual_partners = c1.number_input("Lifetime sexual partners", 0, 50, 1)
            first_intercourse_age = c2.number_input("Age at first intercourse", 0, 50, 20)
            pregnancies = c3.number_input("Pregnancies", 0, 20, 0)
            hc = st.checkbox("Used hormonal contraceptives")
            hc_years = st.slider("Years of hormonal contraceptive use", 0, 40, 0) if hc else 0
            iud = st.checkbox("Used an IUD")
            iud_years = st.slider("Years of IUD use", 0, 40, 0) if iud else 0
            stds = st.checkbox("History of sexually transmitted infections")
            stds_count = st.slider("Number of distinct STIs", 0, 10, 0) if stds else 0
            hpv = st.checkbox("Ever tested positive for HPV")
        else:
            sexual_partners = first_intercourse_age = pregnancies = 0
            hc = hc_years = iud = iud_years = stds = stds_count = hpv = 0

    with st.expander("Breast cancer checklist (optional)", expanded=False):
        st.caption("A transparent point-based checklist based on established epidemiological "
                   "risk factors (NCI / American Cancer Society educational material).")
        include_breast = st.checkbox("Include breast assessment", value=True)
        if include_breast:
            b1, b2 = st.columns(2)
            family_history_breast = b1.selectbox(
                "Close relatives with breast cancer",
                ["none", "one", "multiple"],
                format_func=lambda v: {"none": "None", "one": "One",
                                       "multiple": "Two or more"}[v],
            )
            known_brca = b2.checkbox("Known BRCA1/BRCA2 mutation in the family")
            bb1, bb2, bb3 = st.columns(3)
            prior_biopsy = bb1.checkbox("Previous biopsy (atypical hyperplasia / LCIS)")
            chest_radiation = bb2.checkbox("Chest radiation before age 30")
            dense_breasts = bb3.checkbox("Dense breast tissue (past mammogram)")
            menarche_age = st.number_input("Age your periods started (0 = unknown)", 0, 25, 0)
            bm1, bm2, bm3 = st.columns(3)
            menopause = bm1.selectbox(
                "Menopause status", ["pre", "lt45", "45-55", "gt55", "unknown"],
                format_func=lambda v: {
                    "pre": "Not yet / premenopausal", "lt45": "Before 45",
                    "45-55": "Between 45-55", "gt55": "After 55", "unknown": "Not sure"}[v],
            )
            first_birth = bm2.selectbox(
                "Age when your first child was born", ["na", "lt30", "gte30", "unknown"],
                format_func=lambda v: {
                    "na": "No children", "lt30": "Before 30",
                    "gte30": "At 30 or later", "unknown": "Not sure"}[v],
            )
            breastfeeding = bm3.selectbox(
                "Total time breastfeeding", ["none", "lt12", "gte12"],
                format_func=lambda v: {
                    "none": "None", "lt12": "Under 12 months", "gte12": "12 months or more"}[v],
            )
            hormone_therapy = st.checkbox("Current or past combined hormone replacement therapy")
        else:
            family_history_breast = "none"
            known_brca = prior_biopsy = chest_radiation = dense_breasts = False
            menarche_age = 0
            menopause = "pre"
            first_birth = "na"
            breastfeeding = "none"
            hormone_therapy = False

# ------------------------------- assessment -------------------------------- #

st.markdown("")
run_clicked = st.button("Assess my cancer risk", type="primary", use_container_width=True)

if run_clicked:
    inp = core.default_input()
    inp.update(
        age=age,
        sex=sex,
        heightCm=height_cm if height_cm > 0 else None,
        weightKg=weight_kg if weight_kg > 0 else None,
        familyCancerHistory=family_history,
        smokingStatus=smoking_status,
        cigarettesPerDay=cigarettes_per_day if cigarettes_per_day > 0 else None,
        smokeYears=smoke_years if smoke_years > 0 else None,
        quitYears=quit_years,
        alcoholPerWeek=alcohol,
        exercisePerWeek=exercise,
    )
    inp["lung"].update(lung_flags)
    if sex == "female" and include_cervical:
        inp["cervical"] = core.default_cervical()
        inp["cervical"].update(
            sexualPartners=int(sexual_partners),
            firstIntercourseAge=int(first_intercourse_age),
            pregnancies=int(pregnancies),
            hormonalContraceptives=bool(hc),
            hormonalContraceptivesYears=int(hc_years),
            iud=bool(iud),
            iudYears=int(iud_years),
            stdsHistory=bool(stds),
            stdsCount=int(stds_count),
            hpv=bool(hpv),
        )
    if sex == "female" and include_breast:
        inp["breast"] = core.default_breast()
        inp["breast"].update(
            familyHistory=family_history_breast,
            knownBrca=bool(known_brca),
            priorBiopsy=bool(prior_biopsy),
            chestRadiation=bool(chest_radiation),
            denseBreasts=bool(dense_breasts),
            menarcheAge=int(menarche_age) if menarche_age > 0 else None,
            menopause=menopause,
            firstBirth=first_birth,
            breastfeeding=breastfeeding,
            hormoneTherapy=bool(hormone_therapy),
        )

    with st.spinner("Running the models..."):
        assessment = core.run_assessment(inp)
        suggestions = core.build_suggestions(
            inp, assessment["results"], assessment["bmi"]
        )
    st.session_state["assessment"] = assessment
    st.session_state["suggestions"] = suggestions
    st.session_state["profile"] = {
        "age": age, "sex": sex, "bmi": assessment["bmi"], "packYears": assessment["packYears"]
    }

if "assessment" in st.session_state:
    assessment = st.session_state["assessment"]
    suggestions = st.session_state["suggestions"]
    profile = st.session_state["profile"]

    # profile chips
    chips = [f"**{profile['age']} y**", f"**{profile['sex']}**"]
    if profile["bmi"]:
        chips.append(f"BMI **{profile['bmi']}**")
    if profile["packYears"] is not None and profile["packYears"] > 0:
        chips.append(f"**{profile['packYears']}** pack-years")
    st.markdown(f"Profile: {' &nbsp;|&nbsp; '.join(chips)}")

    # results
    st.subheader("Your risk profile")
    for res in assessment["results"]:
        badge = f"<span class='or-badge or-{res['level']}'>{res['levelLabel'].upper()}</span>"
        st.markdown(
            f"<div class='or-card'><h3 style='margin:0 0 0.15rem 0'>{res['title']} "
            f"{badge}</h3></div>",
            unsafe_allow_html=True,
        )
        left, right = st.columns([1, 2])
        with left:
            if res["modelType"] == "checklist":
                st.metric("Checklist score", f"{res['score']} / {res['maxScore']}")
                st.progress(min(res["score"] / res["maxScore"], 1.0))
            else:
                st.metric("Model score", f"{res['probability'] * 100:.1f}%")
                st.progress(min(res["probability"], 1.0))
            st.caption("low < 10% < moderate < 40% < elevated < 70% < high"
                       if res["id"] == "lung" else
                       "low < 4% < moderate < 10% < elevated < 20% < high"
                       if res["id"] == "cervical" else "")
        with right:
            st.markdown(res["interpretation"])
            if res["factors"]:
                st.markdown("**What moves your score:**")
                data = []
                for f in res["factors"]:
                    signed = f["weight"] * (1 if f["direction"] == "up" else -1)
                    data.append({"factor": f["label"], "impact": signed})
                st.bar_chart(pd.DataFrame(data).set_index("factor"), height=220)
                notes = [f for f in res["factors"] if f.get("note")]
                if notes:
                    st.caption("; ".join(f"{f['label']} ({f['note']})" for f in notes))
        with st.expander("Model, data and limits"):
            if res.get("dataset"):
                st.markdown(
                    f"**Dataset:** {res['dataset']['name']} - {res['dataset']['n']} records, "
                    f"{res['dataset']['positives']} positive cases. "
                    f"[Source]({res['dataset']['url']})"
                )
            if res.get("metrics"):
                st.json(res["metrics"])
            st.markdown(f"<span class='or-note'>{res['modelNote']}</span>",
                        unsafe_allow_html=True)

    # suggestions
    st.subheader("What to do next")
    st.caption("Personalized guidance based on your profile. General education - not a prescription.")
    prio_box = {"high": st.error, "medium": st.warning, "low": st.info}
    for sug in suggestions:
        prio_box[sug["priority"]](f"**{sug['title']}**\n\n{sug['detail']}")

    st.markdown("---")
    st.markdown(
        "**Remember:** OncoRisk is an educational tool built on public datasets. "
        "It cannot diagnose cancer and does not replace professional medical advice, "
        "examination or age-appropriate screening."
    )
else:
    st.info(
        "Fill in your profile in the sidebar (and the cervical / breast sections if "
        "applicable), then press **Assess my cancer risk**."
    )
