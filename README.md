# Clinical Trial Matcher

A tool that takes a patient description (age, sex, conditions, medications, etc.)
and finds currently recruiting clinical trials they may qualify for — with
per-rule eligibility reasoning and ranked matches.

> ⚠️ **Disclaimer:** This is a student portfolio project for educational purposes
> only. It is **not medical advice** and should not be used to make real
> healthcare decisions. Always consult a qualified medical professional.

## How it works (architecture)

```
patient description
      │
      ▼
┌─────────────────────────────────────────────────────────┐
│ 1. RETRIEVAL (search_trials.py)                          │
│    a. Chroma `where` filter excludes trials the patient's │
│       stated age/sex rules out — before ranking anything  │
│    b. Embed query (sentence-transformers all-MiniLM-L6-v2)│
│       → retrieve top-50 candidates from ChromaDB          │
│    c. Re-rank those 50 with a cross-encoder               │
│       (ncbi/MedCPT-Cross-Encoder, biomedical)              │
└─────────────────────────────────────────────────────────┘
      │ top 20
      ▼
┌─────────────────────────────────────────────────────────┐
│ 2. ELIGIBILITY CHECK (eligibility_checker.py)             │
│    Split each trial's inclusion/exclusion criteria into    │
│    individual rules, judge each as MET / NOT_MET / UNKNOWN │
│    via an LLM (Gemini free tier by default; Claude          │
│    optional — see llm_provider.py), one call per trial,     │
│    structured JSON validated with Pydantic                  │
└─────────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────────┐
│ 3. RANKING (rank.py)                                      │
│    Score = Σ(MET inclusion) + 0.5·Σ(NOT_MET exclusion)      │
│            − 0.25·Σ(UNKNOWN); disqualify if any inclusion    │
│    rule is NOT_MET or any exclusion rule is MET              │
└─────────────────────────────────────────────────────────┘
      │ top 5
      ▼
   Streamlit UI (app.py) — ranked matches, per-rule reasons,
   links to ClinicalTrials.gov
```

**Why retrieval is two-stage.** Embeddings are good at *recall* — finding
plausible candidates out of thousands of trials cheaply. A cross-encoder reads
the patient text and a candidate trial's text *together* in one pass (instead
of comparing two independently-computed vectors), which is far slower per pair
but much better at judging "does this one actually fit" — so it only re-ranks
a small pool (50), not the whole collection. See `eval/RESULTS.md` for the
full experiment log behind this design, including two things that were tried
and **didn't** work (chunked embeddings, BM25 hybrid search).

**Why the LLM eligibility step is separate from retrieval.** Retrieval answers
"is this trial topically relevant?" (fast, cheap, works on thousands of
trials). Eligibility checking answers "does *this patient* actually qualify?"
rule by rule (slow, costs an LLM call per trial) — so it only runs on the
~10-20 trials retrieval already narrowed down to, not the full corpus.

## Setup

```bash
# create and activate a virtual environment (using uv)
uv venv
source .venv/bin/activate

# install dependencies
uv pip install -r requirements.txt

# fetch trial data (optional — data/trials.json is already committed;
# re-run this only if you want to refresh it from ClinicalTrials.gov)
uv run python src/fetch_trials.py

# build the local vector index (first run only — also happens
# automatically on Streamlit Cloud; see Deployment below)
uv run python src/build_index.py

# set up your API key
cp .env.example .env
# then edit .env — add your GEMINI_API_KEY (free tier: https://aistudio.google.com/apikey)
# or set LLM_PROVIDER=claude and add ANTHROPIC_API_KEY instead
```

## Running the app

```bash
uv run streamlit run src/app.py
```

## Project structure

```
clinical-trial-matcher/
├── data/trials.json     # fetched trial data (committed — ~13MB, 3,703 recruiting trials)
├── chroma_db/           # vector index (gitignored — rebuilt from data/trials.json)
├── src/
│   ├── fetch_trials.py       # pulls recruiting trials from ClinicalTrials.gov API v2
│   ├── build_index.py        # embeds trials into ChromaDB
│   ├── search_trials.py      # retrieval: embedding search + cross-encoder re-rank
│   ├── patient.py             # Patient data model (Pydantic)
│   ├── rules.py                # splits eligibility criteria text into rules
│   ├── eligibility_filter.py   # hard age/sex filter
│   ├── eligibility_checker.py  # LLM judges each rule MET/NOT_MET/UNKNOWN
│   ├── llm_provider.py         # pluggable LLM backend (Gemini / Claude)
│   ├── rank.py                  # full pipeline: search -> filter -> check -> score
│   └── app.py                    # Streamlit UI
├── eval/
│   ├── test_cases.json         # 30 hand-authored patient cases (you write these)
│   ├── run_eval.py              # recall@5 / @20 / @50, overall + per difficulty
│   ├── eligibility_smoke.py     # end-to-end eligibility check validation
│   └── RESULTS.md               # full experiment log (what was tried, what won)
└── README.md
```

## Evaluation

`eval/run_eval.py` measures retrieval quality: recall@5, recall@20, and
recall@50 — does the correct trial show up in the top 5 / 20 / 50 search
results, before any eligibility checking happens. Test cases live in
`eval/test_cases.json` (30 hand-authored cases spanning 3 conditions ×
3 difficulty levels — easy, tricky/everyday-wording, edge; see
`eval/test_cases.example.json` for the format).

```bash
uv run python eval/run_eval.py
```

### Results

Full experiment log — including the two approaches that were tried and
reverted after regressing — is in **[`eval/RESULTS.md`](eval/RESULTS.md)**.
Summary:

| Stage | recall@5 | recall@20 | recall@50 |
|---|---|---|---|
| Baseline (semantic search only) | 0.200 | 0.333 | — |
| + age/sex hard-filter before ranking | 0.258 | 0.425 | 0.592 |
| + cross-encoder re-rank (MedCPT, biomedical) | **0.342** | **0.450** | 0.592 |

Two retrieval ideas were tried and **reverted** after regressing the eval:
chunking trials' inclusion criteria into separate embeddings (both a naive
per-rule version and a more careful contextual-section version), and hybrid
BM25 + embedding search combined via Reciprocal Rank Fusion. Both are logged
in `eval/RESULTS.md` with root-cause diagnoses, since the "why it didn't
work" is as informative as what did.

`eval/eligibility_smoke.py` validates the LLM eligibility step end-to-end:
runs the real eligibility checker against actual top-20 retrieval results for
5 representative cases (100 trials), confirming every response validates
against the Pydantic schema and spot-checking that trials a patient clearly
doesn't qualify for get `NOT_MET` on the disqualifying rule rather than a
false `MET`.

## Limitations

- **Scope**: only 3 conditions (type 2 diabetes, breast cancer, asthma) and
  only `RECRUITING` trials, fetched once — not kept in sync with
  ClinicalTrials.gov in real time.
- **Retrieval isn't exhaustive.** recall@50 (the ceiling for the current
  pipeline) is 0.592 on the 30-case eval — meaning for a meaningful fraction
  of hand-authored cases, the one "correct" trial a human picked isn't even
  in the top 50 candidates. On a real patient query this likely understates
  the problem less than it sounds, since there are often several
  legitimately-matching trials, not just one — but it means a patient
  shouldn't assume an absence of a trial in the results means no matching
  trial exists.
- **Eligibility judging is LLM-based, not a certified eligibility screen.**
  `UNKNOWN` verdicts are common when the patient description doesn't mention
  a detail a rule asks about (lab values, biomarkers, prior treatment lines)
  — that's intentional (the system is told not to guess), but it means a
  real patient needs a clinician to resolve those, not this tool.
  Hallucination risk, while mitigated by requiring structured JSON output
  and spot-checked in `eligibility_smoke.py`, isn't formally measured against
  a large labeled set of true/false eligibility outcomes.
- **Small eval set.** 30 hand-authored cases is enough to catch large
  regressions and compare design choices directionally, but differences
  under ~0.07 (about 2 cases) are within the set's noise floor — see
  `eval/RESULTS.md` for the full caveat.
- **Latency.** Cross-encoder re-ranking adds ~1.5s per search (CPU-only);
  eligibility checking adds several more seconds per trial (sequential LLM
  calls, rate-limited on the Gemini free tier). Not built for high query
  volume.
- **Not validated against real clinical judgment** — scores and ranks are a
  starting point for a conversation with a doctor, not a substitute for one.

## Deployment (Streamlit Community Cloud)

The app auto-builds its vector index on first run if `chroma_db/` doesn't
exist (see `ensure_index_built()` in `app.py`) — it's gitignored since it's a
derived binary artifact, but `data/trials.json` (the source data) **is**
committed, so a fresh deploy can always rebuild from it. First load takes
~1-2 minutes to embed 3,703 trials; after that it's cached for the
container's lifetime.

1. Push this repo to GitHub (already done if you're reading this on GitHub).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
   GitHub, click "New app."
3. Pick this repo, the `main` branch, and set the main file path to
   `src/app.py`.
4. Click "Advanced settings" **before deploying** and paste your secrets in
   TOML format (this is the only place your API key should ever live —
   never commit it to the repo):
   ```toml
   LLM_PROVIDER = "gemini"
   GEMINI_API_KEY = "your-real-key-here"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```
   (Streamlit exposes root-level secrets both via `st.secrets` and as regular
   environment variables, so the existing `os.environ`-based code works
   unmodified — no code changes needed for deployment.)
5. Click "Deploy." The first load will take a couple of minutes while the
   index builds; subsequent loads are fast.

To update secrets later: app settings → "Secrets" in the Streamlit Cloud
dashboard — never via a commit.
