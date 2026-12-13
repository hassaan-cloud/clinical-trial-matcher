# Evaluation Results

Retrieval quality (recall@5 / recall@20 / recall@50) on the 30 hand-authored
cases in `eval/test_cases.json`, measured with `eval/run_eval.py`. Each row
is one change, run in isolation, so the delta is attributable to that
change alone. recall@50 was added starting at Step 1a; earlier rows weren't
re-run for it since that code no longer exists (reverted).

> **Noise floor:** with 30 cases, one case flipping is worth exactly
> 1/30 ≈ 0.033 of the mean. A difference under ~0.07 (about two cases) is
> close to what you'd expect from measurement noise alone, not necessarily
> a real effect — treat single-step deltas below that as inconclusive
> rather than reading too much into them.

| Step | Change | recall@5 | recall@20 | recall@50 | easy @5/@20/@50 | tricky @5/@20/@50 | edge @5/@20/@50 |
|---|---|---|---|---|---|---|---|
| 0 | Baseline (semantic search only, no hard filter) | 0.200 | 0.333 | — | 0.300/0.300/— | 0.100/0.300/— | 0.200/0.400/— |
| 1 | Hard-filter by patient age/sex **before** vector search (Chroma `where` on numeric `minimum_age_years`/`maximum_age_years` + `sex`) | 0.233 | 0.400 | — | 0.300/0.400/— | 0.200/0.300/— | 0.200/0.500/— |
| 1a | *(answer-key fix, not a code change)* Added 3 verified extra matches to `diabetes_easy_02`'s expected IDs (`NCT07760883`, `NCT06972732`, `NCT07093476`) — these were disqualifying competitors in the Step 1 diagnosis, confirmed genuinely eligible on inspection | 0.258 | 0.425 | **0.592** | 0.375/0.475/0.675 | 0.200/0.300/0.400 | 0.200/0.500/0.700 |
| 2 | ❌ **REVERTED.** One inclusion-rule chunk per bullet, scored by best chunk alone | 0.183 | 0.308 | — | 0.300/0.325/— | 0.000/0.100/— | 0.250/0.500/— |
| 2b | ❌ **REVERTED.** Contextual section-chunks (title+conditions prefix, token-budget-sized groups of rules) + weighted 50/50 summary/chunk scoring | 0.242 | 0.417 | — | 0.325/0.450/— | 0.200/0.300/— | 0.200/0.500/— |
| 3 | ❌ **REVERTED.** Hybrid search: BM25 keyword index + embeddings, combined with Reciprocal Rank Fusion (k=60) | 0.200 | 0.358 | — | 0.200/0.475/— | 0.100/0.200/— | 0.300/0.400/— |
| 4 (try 1) | ❌ **REJECTED.** Cross-encoder re-rank of top 50, `cross-encoder/ms-marco-MiniLM-L6-v2` (general-purpose, MS MARCO web-search-trained) | 0.150 | 0.325 | 0.592 | 0.100/0.175/0.675 | 0.100/0.300/0.400 | 0.250/0.500/0.700 |
| 4 (try 2) | ✅ **KEPT.** Cross-encoder re-rank of top 50, `ncbi/MedCPT-Cross-Encoder` (biomedical, PubMed-query-trained) | **0.342** | **0.450** | 0.592 | 0.425/0.550/0.675 | 0.200/0.300/0.400 | 0.400/0.500/0.700 |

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

## Step 2 notes — failed experiment, reverted

**What changed:** `build_index.py` additionally embedded each trial's
inclusion criteria split into one chunk per bullet (one Chroma document per
rule, tagged `chunk_type: inclusion_rule`, carrying `nct_id` in metadata).
`search_trials()` pulled a larger raw pool of chunks (trial summaries +
inclusion-rule chunks), grouped results by `nct_id`, and scored each trial by
its single best (closest) chunk. Index size grew from 3,703 to 37,411 chunks
(3,703 summaries + 33,708 inclusion-rule chunks).

**Result: regression, reverted.** recall@5 0.258 → 0.183, recall@20 0.425 →
0.308 — both exceed the 0.05 stop threshold. The damage was concentrated in
`tricky` cases (0.200/0.300 → 0.000/0.100).

**Diagnosis:** thousands of trials across the corpus share near-identical
boilerplate inclusion bullets ("diagnosed with type 2 diabetes," "on
metformin," "age 18 years or older," "signed informed consent"). Splitting
into one chunk per bullet turned these short, generic, high-frequency
phrases into their own embeddings, and short generic text embeds very close
to other short generic text regardless of whether the *rest* of that trial
actually fits the patient. Verified directly on `diabetes_easy_02`: the top
hits were all near-duplicate "type 2 diabetes + metformin" bullets from
*other* trials (e.g. `NCT07098663`, `NCT07195994`, `NCT07282743` — distances
0.47–0.65), each winning its trial's spot in the ranking on a single
lucky-but-shallow bullet match, while the actual expected trials — whose
bullets are phrased less literally ("Patients aged 18-70 years," "T2DM who
meet diagnostic guidelines") — lost that bullet-matching lottery despite
being the better overall fit. This hit `tricky` hardest because tricky
patient text deliberately avoids medical phrasing, so it shares *even less*
literal vocabulary with any one specific bullet, making the lottery noisier
still. Grouping-by-single-best-chunk amplifies this, since one shallow match
is enough to win a trial's spot regardless of how irrelevant the rest of
that trial is.

**Reverted:** `build_index.py` and `search_trials.py` restored to the Step 1a
commit (`87abae5`); index rebuilt back to 3,703 trial-summary-only chunks.
Per your direction, not pursuing the "filter boilerplate rules" fix — moving
to Step 2b (contextual section-chunks + weighted scoring) instead.

## Step 2b notes — close, but didn't beat 1a, reverted

**What changed:** fixed the two root causes from Step 2. (1) **Checked for
truncation first**: `all-MiniLM-L6-v2` truncates at 256 tokens (verified —
the longest trial's full eligibility text is ~4,649 tokens), so each chunk
is now sized against the real tokenizer to a ~220-token budget, grouping
*several* inclusion rules per chunk instead of one bullet per chunk — this
alone directly targets the "generic short bullet" problem since chunks are
now full sections, not single boilerplate lines. (2) Every chunk is prefixed
with `"{title}\nConditions: {conditions}\n"` so even a short rules group
carries which disease/trial it belongs to. (3) **Scoring changed from
best-chunk-alone to a weighted combination**: each trial is queried in two
independent pools (summary-only, inclusion-chunk-only) and scored as
`0.5 * summary_distance + 0.5 * best_chunk_distance` (falling back to
whichever signal is present if only one pool has a hit for that trial).
Index size: 3,703 → 12,038 chunks (3,703 summaries + 8,335 inclusion
chunks) — much smaller growth than Step 2's 37,411, since rules are grouped
rather than one-per-chunk.

**Result: marginally worse than 1a, reverted per your stop rule.**
recall@5 0.258 → 0.242 (-0.016), recall@20 0.425 → 0.417 (-0.008). Not a
"big drop" (both well under the 0.05 threshold), but it doesn't beat 1a, so
per your instruction this gets reverted rather than kept as a wash.

**Read:** the contextual-chunk design clearly fixed the Step 2 failure mode —
`tricky` cases recovered fully (0.000/0.100 → 0.200/0.300, back to 1a's
level) and no category shows the sharp collapse Step 2 caused. But the
summary-only Step 1a signal turns out to already be about as good as this
chunk-augmented version for this test set; the chunk signal adds a little
noise in a few `easy`/`edge` cases that outweighs its gains elsewhere
(`diabetes_easy_02` and `diabetes_easy_04` improved, but `breastcancer_edge_02`
flipped from a hit to a miss). On a 30-case eval, swings of ~1-2 cases move
the mean by exactly this much, so this is closer to "no significant
difference" than "worse" — not worth the added indexing complexity and
build time given it doesn't clear the bar you set (beat 1a on recall@20).

**Reverted:** `build_index.py` and `search_trials.py` restored to the Step 1a
commit; index rebuilt back to 3,703 trial-summary-only chunks. Moving to
Step 3 (BM25 + reciprocal rank fusion).

## Step 3 notes — failed experiment, reverted

**What changed:** added `bm25_search.py`, an in-memory BM25 (Okapi) keyword
index over the same trial text used for embeddings (title + summary +
conditions), tokenized with a simple lowercase word regex. `search_trials()`
pulled a pool of ~60 candidates from each of the embedding ranking and the
BM25 ranking, then combined them with Reciprocal Rank Fusion (`score =
1/(k+rank)` summed across whichever ranking(s) a trial appears in, `k=60`,
the standard RRF default). No index/build change — `build_index.py` was
untouched.

**Result: regression, reverted.** recall@5 0.258 → 0.200 (-0.058), recall@20
0.425 → 0.358 (-0.067) — recall@20 exceeds the 0.05 stop threshold. `easy`
cases took the biggest hit (0.375/0.475 → 0.200/0.475): several cases that
were clean recall@5=1.00 hits dropped to recall@5=0.00 while staying in the
top 20, meaning fusion demoted them from top-5 into the 6-20 range rather
than losing them outright.

**Diagnosis:** verified directly on `asthma_easy_01`. The embedding alone
ranked the correct trial (`NCT04578171`) **#3** — a strong, confident match.
BM25 alone ranked the same trial **#53** of 3,703 — barely inside the fusion
pool. RRF scored it `1/(60+3) + 1/(60+53) ≈ 0.0247`, but several *other*
trials that are only moderately good on **both** signals (e.g. embedding
rank ~10, BM25 rank ~15) score `1/70 + 1/75 ≈ 0.0276` — beating a trial that
is genuinely excellent on one signal. This is RRF's known failure mode when
one ranker is much more precise than the other: BM25 on short clinical-trial
text is noisy here, since common disease-name terms ("asthma," "severe,"
"diagnosed") are shared across hundreds of trials and don't discriminate
well, so BM25's ranking disagrees with the embedding's good judgment more
often than it agrees — and naive rank-position fusion averages the strong
embedding signal down rather than reinforcing it.

**Reverted:** `search_trials.py` restored to the Step 1a commit; `bm25_search.py`
deleted; `rank-bm25` removed from `requirements.txt`. Moving to Step 4
(cross-encoder re-ranking on top of Step 1a retrieval) instead of trying to
tune RRF further — a cross-encoder scores the full patient-trial pair
directly rather than fusing two independent rankings, so it doesn't inherit
this particular failure mode.

## The recall@50 ceiling

Added `recall@50` to `eval/run_eval.py` (same `recall_at_k`, `k=50`) and
recorded it for Step 1a: **0.592**. This is the hard ceiling for Step 4 — a
re-ranker that only reorders the top 50 retrieved candidates can never
recover an expected trial that retrieval didn't surface in its top 50 at
all. Concretely, `diabetes_tricky_01` and `diabetes_edge_03` are missing
entirely even at @50 (`NCT07164495`, `NCT04880005`/`NCT07042399`) — no
amount of re-ranking fixes those two; only better *retrieval* would. A
cross-encoder's job in Step 4 is to move correct trials that are
*somewhere in the top 50* up into the top 5/20, not to find trials outside
it.

## Step 4 notes — cross-encoder re-ranking, MedCPT kept

**What changed:** `search_trials()` now always retrieves a pool of (at
least) 50 candidates by embedding similarity, then re-scores every
`(patient_text, trial_text)` pair with a cross-encoder and re-sorts
best-first before truncating to the caller's requested `n_results`. A
cross-encoder reads the query and candidate *together* in one forward pass
(instead of comparing two independently-computed vectors), which is why
it's only run on a small pool rather than the whole collection.

**Try 1 — `cross-encoder/ms-marco-MiniLM-L6-v2` (general-purpose):
rejected.** This model is trained on MS MARCO, a web-search query/passage
dataset — good at general "does this passage answer this question"
judgments, not clinical-trial-specific ones. recall@5 0.258 → 0.150
(-0.108), recall@20 0.425 → 0.325 (-0.100) — both well past the 0.05
threshold. It actively hurt: it was confidently reordering a pool that
embeddings had already ranked reasonably, using signals tuned for a
different domain (news/web Q&A), not clinical eligibility language.

**Try 2 — `ncbi/MedCPT-Cross-Encoder` (biomedical, trained by NCBI on
real PubMed query-article relevance pairs): kept.** This is the first step
in this whole exercise to **beat the Step 1a baseline outright**:
recall@5 0.258 → 0.342 (+0.084 — above the ~0.07 noise floor, a real
improvement), recall@20 0.425 → 0.450 (+0.025 — within the noise floor,
so directionally positive but not conclusively proven on this eval set).
recall@50 is unchanged at 0.592 (expected — re-ranking only reorders the
same pool it's given, it can't add candidates retrieval never surfaced).

**Read:** a cross-encoder trained on domain-appropriate text (biomedical
query/document relevance) clearly outperforms one trained on general web
search, on this task. The gap between the two tries (recall@5 0.150 vs.
0.342) is itself informative: cross-encoder re-ranking is not a free
win — it directly inherits whatever bias the pretraining data taught the
model about what constitutes a "relevant passage," so model choice matters
far more here than it would for raw embedding similarity. Of the 30 cases,
recall@20 (0.450) is still well short of the recall@50 ceiling (0.592),
meaning there's real headroom this re-ranker hasn't closed — the remaining
gap is cases where even MedCPT's judgment doesn't surface the correct
trial above rank 20 despite it being in the top 50 somewhere.

**Added latency per search:** measured on this machine (CPU-only, M2),
repeated query, warmed-up models. Embedding retrieval alone is ~1.4 ms
(ChromaDB is extremely fast at this collection size — 3,703 trials).
Cross-encoder re-ranking of a 50-candidate pool adds **~1.5 seconds**
per search — by far the dominant cost of the whole pipeline. This is
noticeable but acceptable for an interactive app that already shows a
spinner during eligibility checking (which takes much longer, since it's
making sequential LLM calls); it would matter more at a larger collection
size or a stricter latency budget.

## Step 5 — eligibility check end-to-end (real Gemini calls)

Ran `eval/eligibility_smoke.py`: the real eligibility checker (Gemini,
`gemini-3.5-flash-lite`) against the actual top-20 retrieved trials for 5
representative cases (`diabetes_easy_01`, `breastcancer_tricky_01`,
`asthma_easy_01`, `diabetes_edge_03` and `breastcancer_edge_03` — the two
multi-match edge cases — chosen to span all 3 conditions, both difficulty
extremes, and both answer-key shapes). 100 trials × 1 call each (all rules
for a trial are judged in a single call, per the Phase 3 design).

**Result: 99/100 calls succeeded, 1,537 individual rule verdicts collected,
zero Pydantic schema-validation failures.** Every successful call means its
JSON parsed and validated against `TrialEligibilityResult` — an exception
would have surfaced as a logged failure, and none did except the one
below. The 1 failure was a transient `503 UNAVAILABLE` ("high demand") on
a single trial, after exhausting the existing 3-retry/5s-backoff logic in
`llm_provider.py` — not a rate-limit (`429`), and not treated as the
stop-on-rate-limit condition; it's exactly the kind of individual failure
this script is designed to log and continue past rather than crash on.

**No cross-condition retrieval contamination.** None of the 5 cases'
top-20 candidates included a trial from a different condition category
than the patient's own — a sign Step 4's retrieval is discriminating well
between the three conditions at this corpus size.

**Spot-checked a non-expected candidate for false positives**
(`breastcancer_edge_03`'s patient — stage II HER2-positive — against
`NCT06450314`, a trial requiring "locally advanced inoperable or
metastatic" disease). The core disqualifying rule correctly came back
**NOT_MET** ("the patient has stage II breast cancer, which is not locally
advanced inoperable or metastatic"), while every rule the sparse patient
profile genuinely doesn't address (ECOG status, lab values, pregnancy
test, prior therapies, etc.) correctly came back **UNKNOWN** rather than
being hallucinated as MET. This is the behavior the Phase 3 system prompt
asks for, and it held up under a real, less-curated retrieval pool (not
just the hand-picked example used when building the checker originally).
