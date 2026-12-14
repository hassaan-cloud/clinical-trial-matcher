"""
Streamlit UI: a patient describes themselves, and the app shows the top
5 recruiting clinical trials they may qualify for, with per-rule reasons.
"""

import streamlit as st

from patient import Patient
from rank import rank_trials_for_patient
from search_trials import _get_collection

st.set_page_config(page_title="Clinical Trial Matcher", page_icon="🧪")


@st.cache_resource(show_spinner="Setting up trial database (first run only, ~1-2 min)...")
def ensure_index_built() -> int:
    """
    On a fresh deploy (e.g. Streamlit Cloud), chroma_db/ doesn't exist yet
    (it's gitignored — rebuilt from data/trials.json instead of committing a
    binary vector store). Build it once per running app process; cached so
    later reruns/sessions in the same container skip straight past this.
    """
    collection = _get_collection()
    if collection.count() == 0:
        import build_index

        build_index.main()
        collection = _get_collection()
    return collection.count()


ensure_index_built()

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

    progress_bar = st.progress(0.0, text="Checking eligibility rules...")

    def update_progress(done: int, total: int) -> None:
        fraction = done / total if total else 1.0
        progress_bar.progress(fraction, text=f"Checking eligibility rules... ({done}/{total} trials)")

    try:
        with st.spinner("Searching trials..."):
            ranked, eligibility_degraded = rank_trials_for_patient(
                patient, n_results=20, top_n=5, progress_callback=update_progress
            )
    except Exception as e:
        # Safety net for anything unexpected (e.g. retrieval itself failing)
        # — never show a raw traceback for a background infrastructure hiccup.
        progress_bar.empty()
        st.error(f"⚠️ Something went wrong while finding trials ({e}). Please try again.")
        st.stop()

    progress_bar.empty()

    if eligibility_degraded:
        st.warning(
            "⚠️ The LLM provider (including the fallback model) was unavailable for some "
            "trials after retrying — likely temporary overload. Trials below are ranked "
            "by search relevance; any trial marked **❔ Eligibility not checked** doesn't "
            "have per-rule reasons yet. Try again in a few minutes for complete results."
        )

    if not ranked:
        st.info("No matching recruiting trials found for this patient description.")
    else:
        st.subheader(f"Top {len(ranked)} matches")

        for rank_position, result in enumerate(ranked, start=1):
            meta = result.trial_meta
            nct_id = meta["nct_id"]
            trial_url = f"https://clinicaltrials.gov/study/{nct_id}"

            if result.verdicts:
                status_badge = "⚠️ Likely not eligible" if result.disqualified else "✅ Possible match"
                score_label = f"score: {result.score:.1f}"
            else:
                status_badge = "❔ Eligibility not checked"
                score_label = "search relevance only"

            with st.expander(
                f"{rank_position}. {meta['title']}  —  {status_badge}  ({score_label})",
                expanded=(rank_position == 1),
            ):
                st.markdown(f"**Trial ID:** [{nct_id}]({trial_url})")
                st.markdown(f"**Conditions:** {', '.join(meta.get('conditions', []))}")

                if result.verdicts:
                    st.markdown("**Eligibility rules:**")
                    for v in result.verdicts:
                        icon = {"MET": "✅", "NOT_MET": "❌", "UNKNOWN": "❔"}[v.verdict]
                        st.markdown(f"- {icon} **[{v.rule_type}]** {v.rule_text}  \n  _{v.reason}_")
                elif eligibility_degraded:
                    st.caption(
                        "Eligibility rules couldn't be checked for this trial right now. "
                        "It's shown because it matched the patient description well."
                    )
