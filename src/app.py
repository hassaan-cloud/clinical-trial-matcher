"""
Streamlit UI: a patient describes themselves, and the app shows the top
5 recruiting clinical trials they may qualify for, with per-rule reasons.

Flow: input check (normalize spelling, flag odd combos) -> search + rank +
eligibility check -> if any verdicts came back UNKNOWN, offer up to 3
follow-up questions whose answers would resolve the most of them, and let
the user re-run with those answers folded in.
"""

import streamlit as st

from followup import generate_followup_questions
from input_check import check_patient_input
from patient import Patient
from rank import blocks_patient, rank_trials_for_patient, summarize_disqualifying_reasons
from search_trials import _get_collection

st.set_page_config(page_title="Clinical Trial Matcher", page_icon="🧪")


@st.cache_resource(show_spinner="Building trial index — first load takes a few minutes...")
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


def run_pipeline(patient: Patient, run_input_check: bool) -> dict:
    """
    Runs the input-check step (optional) and the full search -> rank ->
    eligibility pipeline, returning everything the UI needs to render.
    Never raises for an LLM-side failure — input check and follow-up
    question generation are both best-effort and silently skipped on
    error (eligibility checking already degrades gracefully on its own).
    """
    input_check = None
    if run_input_check:
        try:
            input_check = check_patient_input(patient)
        except Exception:
            input_check = None

    if input_check:
        search_patient = Patient(
            age=patient.age,
            sex=patient.sex,
            conditions=input_check.normalized_conditions or patient.conditions,
            medications=input_check.normalized_medications or patient.medications,
            notes=patient.notes,
        )
    else:
        search_patient = patient

    progress_bar = st.progress(0.0, text="Checking eligibility rules...")

    def update_progress(done: int, total: int) -> None:
        fraction = done / total if total else 1.0
        progress_bar.progress(fraction, text=f"Checking eligibility rules... ({done}/{total} trials)")

    try:
        with st.spinner("Searching trials..."):
            ranked, degraded = rank_trials_for_patient(
                search_patient, n_results=20, top_n=5, progress_callback=update_progress
            )
    except Exception as e:
        # Safety net for anything unexpected (e.g. retrieval itself failing)
        # — never show a raw traceback for a background infrastructure hiccup.
        progress_bar.empty()
        st.error(f"⚠️ Something went wrong while finding trials ({e}). Please try again.")
        # The error above already tells the user; don't also flag it as an
        # interrupted search on their next click.
        st.session_state.pop("search_in_progress", None)
        st.stop()

    progress_bar.empty()

    unknown_rule_texts = [
        v.rule_text for r in ranked for v in r.verdicts if v.answer == "UNKNOWN"
    ]
    try:
        followups = generate_followup_questions(unknown_rule_texts)
    except Exception:
        followups = []

    return {
        "patient": search_patient,
        "ranked": ranked,
        "degraded": degraded,
        "input_check": input_check,
        "followups": followups,
    }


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

# A search takes minutes. If the connection drops or the app reruns while one is
# running, Streamlit stops the script mid-search and the next run starts fresh.
# "search_in_progress" is set before a search and cleared only once it finishes,
# so still finding it set here (without a new submit) means the last search was
# cut off. Without this, the page would silently keep showing the PREVIOUS
# patient's results under the new patient's form.
interrupted = st.session_state.pop("search_in_progress", None)
if interrupted and not submitted:
    if interrupted == "followup":
        st.warning(
            "⚠️ Re-running with your answers didn't finish (the connection to the app "
            "may have dropped). The results below are from **before** your answers. "
            "Please submit them again."
        )
    else:
        st.warning(
            "⚠️ Your last search didn't finish (the connection to the app may have "
            "dropped while it was running; searches can take several minutes). "
            "Please click **Find matching trials** again."
        )

if submitted:
    raw_patient = Patient(
        age=age,
        sex=sex,
        conditions=[c.strip() for c in conditions.split(",") if c.strip()],
        medications=[m.strip() for m in medications.split(",") if m.strip()],
        notes=notes,
    )
    # Drop the previous patient's results right away, so they can never be
    # shown under this new patient, not even while this search is running.
    st.session_state.pop("result", None)
    st.session_state.search_in_progress = "new"
    st.session_state.result = run_pipeline(raw_patient, run_input_check=True)
    del st.session_state["search_in_progress"]

if "result" in st.session_state:
    result = st.session_state.result
    input_check = result["input_check"]
    ranked = result["ranked"]
    degraded = result["degraded"]

    if input_check:
        st.info(f"**Interpreted as:** {input_check.interpreted_summary}")
        for w in input_check.warnings:
            st.warning(f"**{w.concern}** — {w.reason}")

    if degraded:
        st.warning(
            "⚠️ The LLM provider (including the fallback model) was unavailable for some "
            "trials after retrying — likely temporary overload. Trials below are ranked "
            "by search relevance; any trial marked **❔ Eligibility not checked** doesn't "
            "have per-rule reasons yet. Try again in a few minutes for complete results."
        )

    checked = [r for r in ranked if r.verdicts]
    all_disqualified = bool(checked) and all(r.disqualified for r in checked)

    if not ranked:
        st.info("No matching recruiting trials found for this patient description.")
    else:
        if all_disqualified:
            st.error(
                "**No clear matches.** Every trial checked was disqualified by at least "
                "one eligibility rule for this patient."
            )
            reasons = summarize_disqualifying_reasons(checked)
            if reasons:
                st.markdown("**Most common disqualifying issues:**")
                for reason in reasons:
                    st.markdown(f"- {reason}")
            st.caption("Trials are still listed below, with the specific rules that ruled each one out.")

        st.subheader(f"Top {len(ranked)} matches")

        for rank_position, trial_result in enumerate(ranked, start=1):
            meta = trial_result.trial_meta
            nct_id = meta["nct_id"]
            trial_url = f"https://clinicaltrials.gov/study/{nct_id}"

            if trial_result.verdicts:
                status_badge = (
                    "⚠️ Likely not eligible" if trial_result.disqualified else "✅ Possible match"
                )
                score_label = f"score: {trial_result.score:.1f}"
            else:
                status_badge = "❔ Eligibility not checked"
                score_label = "search relevance only"

            with st.expander(
                f"{rank_position}. {meta['title']}  —  {status_badge}  ({score_label})",
                expanded=(rank_position == 1),
            ):
                st.markdown(f"**Trial ID:** [{nct_id}]({trial_url})")
                st.markdown(f"**Conditions:** {', '.join(meta.get('conditions', []))}")

                if trial_result.verdicts:
                    st.markdown("**Eligibility rules:**")
                    st.caption(
                        "✅ doesn't block this patient  •  ❌ blocks this patient  •  ❓ unknown"
                    )
                    for v in trial_result.verdicts:
                        if v.answer == "UNKNOWN":
                            icon = "❓"
                        elif blocks_patient(v):
                            icon = "❌"
                        else:
                            icon = "✅"
                        st.markdown(f"- {icon} **[{v.rule_type}]** {v.rule_text}  \n  _{v.reason}_")
                elif degraded:
                    st.caption(
                        "Eligibility rules couldn't be checked for this trial right now. "
                        "It's shown because it matched the patient description well."
                    )

    followups = result["followups"]
    if followups:
        st.subheader("A few questions could sharpen these results")
        st.caption(
            "Several eligibility rules above came back unresolved because the description "
            "didn't mention these details. Answering any of them and re-running may clear "
            "some of those up."
        )
        with st.form("followup_form"):
            answers = []
            for q in followups:
                # Keyed by question text (not position) so a new round of
                # different questions never inherits a stale answer that was
                # typed into whatever question previously occupied that slot.
                answer = st.text_input(q.question, key=f"followup_{hash(q.question)}")
                answers.append((q.question, answer))

            followup_submitted = st.form_submit_button("Re-run with these answers")

        if followup_submitted:
            answered = [(q, a) for q, a in answers if a.strip()]
            if answered:
                qa_block = "\n".join(f"{q} {a.strip()}" for q, a in answered)
                base_patient = result["patient"]
                augmented_patient = Patient(
                    age=base_patient.age,
                    sex=base_patient.sex,
                    conditions=base_patient.conditions,
                    medications=base_patient.medications,
                    notes=(base_patient.notes + "\n" + qa_block).strip(),
                )
                # Same patient, so keep the current results visible if this gets
                # cut off; the warning at the top says they predate the answers.
                st.session_state.search_in_progress = "followup"
                st.session_state.result = run_pipeline(augmented_patient, run_input_check=False)
                del st.session_state["search_in_progress"]
                st.rerun()
