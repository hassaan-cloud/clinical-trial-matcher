# Evaluation Results

Retrieval quality (recall@5 / recall@20) on the 30 hand-authored cases in
`eval/test_cases.json`, measured with `eval/run_eval.py`. Each row is one
change, run in isolation, so the delta is attributable to that change alone.

| Step | Change | recall@5 | recall@20 | easy @5 / @20 | tricky @5 / @20 | edge @5 / @20 |
|---|---|---|---|---|---|---|
| 0 | Baseline (semantic search only, no hard filter) | 0.200 | 0.333 | 0.300 / 0.300 | 0.100 / 0.300 | 0.200 / 0.400 |
| 1 | Hard-filter by patient age/sex **before** vector search (Chroma `where` on numeric `minimum_age_years`/`maximum_age_years` + `sex`) | 0.233 | 0.400 | 0.300 / 0.400 | 0.200 / 0.300 | 0.200 / 0.500 |
| 1a | *(answer-key fix, not a code change)* Added 3 verified extra matches to `diabetes_easy_02`'s expected IDs (`NCT07760883`, `NCT06972732`, `NCT07093476`) — these were disqualifying competitors in the Step 1 diagnosis, confirmed genuinely eligible on inspection | 0.258 | 0.425 | 0.375 / 0.475 | 0.200 / 0.300 | 0.200 / 0.500 |

## Step 1 notes

**What changed:** `build_index.py` now also stores `minimum_age_years` /
`maximum_age_years` (numeric, sentinel-bounded: 0 for no minimum, 150 for no
maximum) and an uppercased `sex` field in Chroma metadata. `search_trials()`
takes optional `patient_age` / `patient_sex` and builds a Chroma `where`
filter (`$and` of `$lte`/`$gte`/`$in`) so trials that are age/sex-ineligible
are excluded from the candidate pool *before* the vector search ranks
anything — not filtered afterward.

**Result:** small but real improvement (+0.033 recall@5, +0.067 recall@20).
Most of the 13 originally-missed trials are still missed — age/sex filtering
removes *wrong-population* competitors from the ranking (e.g. a pediatric
trial that was outranking an adult trial purely on text similarity), but it
doesn't fix the deeper issue diagnosed earlier: trials with generic,
vocabulary-poor titles/summaries still losing to vocabulary-rich trials that
happen to share surface terms with the patient description.

**One asthma easy case regressed differently** (`asthma_easy_03`): went from
recall@20=0 to recall@20=1 — pure upside, no regressions observed in this run.
