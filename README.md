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
- **Eligibility checking**: Claude API judges each eligibility rule as MET / NOT_MET / UNKNOWN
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
# then edit .env and add your ANTHROPIC_API_KEY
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

## Evaluation results

_To be added in Phase 5/6._

## Limitations

_To be added in Phase 7._
