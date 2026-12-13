"""
Streamlit UI: a patient describes themselves, and the app shows the top
5 recruiting clinical trials they may qualify for, with per-rule reasons.
"""

import streamlit as st

from patient import Patient
from rank import rank_trials_for_patient

st.set_page_config(page_title="Clinical Trial Matcher", page_icon="🧪")

st.title("🧪 Clinical Trial Matcher")
st.warning(
    "**Not medical advice.** This is a student portfolio project for educational "
    "purposes only. Always consult a qualified medical professional before acting "
    "on anything shown here."
)

st.markdown(
    "Describe a patient below. The app searches currently **recruiting** trials "
    "for type 2 diabetes, breast cancer, and asthma, checks eligibility rules with "
    "an LLM, and shows the top 5 ranked matches with reasons."
)

with st.form("patient_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=0, max_value=120, value=55)
    with col2:
        sex = st.selectbox("Sex", ["female", "male"])

    conditions = st.text_input(
        "Conditions (comma-separated)", placeholder="e.g. type 2 diabetes, hypertension"
    )
    medications = st.text_input(
        "Medications (comma-separated)", placeholder="e.g. metformin, lisinopril"
    )
    notes = st.text_area(
        "Other notes", placeholder="e.g. not pregnant, non-smoker, ECOG status, etc."
    )

    submitted = st.form_submit_button("Find matching trials")

if submitted:
    patient = Patient(
        age=age,
        sex=sex,
        conditions=[c.strip() for c in conditions.split(",") if c.strip()],
        medications=[m.strip() for m in medications.split(",") if m.strip()],
        notes=notes,
    )

    with st.spinner("Searching trials and checking eligibility rules..."):
        ranked = rank_trials_for_patient(patient, n_results=20, top_n=5)

    if not ranked:
        st.info("No matching recruiting trials found for this patient description.")
    else:
        st.subheader(f"Top {len(ranked)} matches")

        for rank_position, result in enumerate(ranked, start=1):
            meta = result.trial_meta
            nct_id = meta["nct_id"]
            trial_url = f"https://clinicaltrials.gov/study/{nct_id}"

            status_badge = "⚠️ Likely not eligible" if result.disqualified else "✅ Possible match"
            with st.expander(
                f"{rank_position}. {meta['title']}  —  {status_badge}  (score: {result.score:.1f})",
                expanded=(rank_position == 1),
            ):
                st.markdown(f"**Trial ID:** [{nct_id}]({trial_url})")
                st.markdown(f"**Conditions:** {', '.join(meta.get('conditions', []))}")

                st.markdown("**Eligibility rules:**")
                for v in result.verdicts:
                    icon = {"MET": "✅", "NOT_MET": "❌", "UNKNOWN": "❔"}[v.verdict]
                    st.markdown(f"- {icon} **[{v.rule_type}]** {v.rule_text}  \n  _{v.reason}_")
