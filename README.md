# Clinical Trial Matcher

A tool that takes a patient description (age, sex, conditions, medications, etc.)
and finds currently recruiting clinical trials they may qualify for — with
per-rule eligibility reasoning and ranked matches.

> ⚠️ **Disclaimer:** This is a student portfolio project for educational purposes
> only. It is **not medical advice** and should not be used to make real
> healthcare decisions. Always consult a qualified medical professional.

## How it works (architecture)

_To be filled in as phases are built:_

- **Data**: trial data pulled from the [ClinicalTrials.gov API v2](https://clinicaltrials.gov/data-api/api)
- **Embeddings + retrieval**: `sentence-transformers` embeddings stored in `ChromaDB`
- **Eligibility checking**: an LLM (Gemini free tier by default, Claude optional) judges each eligibility rule as MET / NOT_MET / UNKNOWN
- **UI**: Streamlit app showing ranked matches with reasons

## Setup

```bash
# create and activate a virtual environment (using uv)
uv venv
source .venv/bin/activate

# install dependencies
uv pip install -r requirements.txt

# set up your API key
cp .env.example .env
# then edit .env — add your GEMINI_API_KEY (free tier: https://aistudio.google.com/apikey)
# or set LLM_PROVIDER=claude and add ANTHROPIC_API_KEY instead
```

## Project structure

```
clinical-trial-matcher/
├── data/     # fetched trial data (not committed)
├── src/      # application source code
├── eval/     # test patient cases + evaluation scripts
└── README.md
```

## Status

🚧 Work in progress — built in phases as a learning project.

## Evaluation

`eval/run_eval.py` measures retrieval quality: recall@5 and recall@20 — i.e. does
the correct trial show up in the top 5 / top 20 search results, before any
eligibility checking happens.

Test cases live in `eval/test_cases.json` (you write these yourself — see
`eval/test_cases.example.json` for the format):

```json
{
  "cases": [
    {
      "id": "case_001",
      "patient": {
        "age": 55,
        "sex": "female",
        "conditions": ["type 2 diabetes"],
        "medications": ["metformin"],
        "notes": "Not pregnant"
      },
      "expected_trial_ids": ["NCT01234567"]
    }
  ]
}
```

Run with:

```bash
cp eval/test_cases.example.json eval/test_cases.json
# edit eval/test_cases.json with real patient cases + correct trial IDs
uv run python eval/run_eval.py
```

### Results

_To be added once real test cases are written and Phase 6 (re-ranking) is compared._

## Limitations

_To be added in Phase 7._
