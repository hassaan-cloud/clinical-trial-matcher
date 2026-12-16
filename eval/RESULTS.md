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

**Held-out check (final pipeline, run once — see "Held-out test set" at the end):**

| Set | Cases | recall@5 | recall@20 | recall@50 | easy @5/@20/@50 | tricky @5/@20/@50 | edge @5/@20/@50 |
|---|---|---|---|---|---|---|---|
| Dev set (above, Step 4 try 2) | 30 | 0.342 | 0.450 | 0.592 | 0.425/0.550/0.675 | 0.200/0.300/0.400 | 0.400/0.500/0.700 |
| **Held-out set** | **66** | **0.394** | **0.545** | **0.667** | 0.455/0.500/0.545 | 0.364/0.591/0.818 | 0.364/0.545/0.636 |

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

## Step 5b — verdict consistency across repeated calls, temperature=0

Prompted by a real inconsistency found live: the same patient/trial/rule
("Participants receiving treatment with three glucose-lowering
medications", exclusion) got `NOT_MET` in one run and `MET` in another,
with nearly identical stated reasoning in both ("patient is only on
metformin monotherapy") — a self-contradictory output, not just an
ambiguous-case coin flip. Set `temperature=0` on all Gemini eligibility
calls in `llm_provider.py` and measured whether it actually helps.

**Method** (`eval/consistency_check.py`): the same 5 Step-5 cases
(`diabetes_easy_01`, `breastcancer_tricky_01`, `asthma_easy_01`,
`diabetes_edge_03`, `breastcancer_edge_03`), but their **top 5** retrieved
trials each, not the full top 20 — batching (5 trials/call) keeps this at
1 call per case per repeat, so 5 cases × 3 repeats × 2 temperature
conditions = 30 calls total, bounded enough to run live in-session. This
is a reduced-scope measurement, not a full top-20 sweep — flagging that so
it isn't mistaken for the same coverage as Step 5. Calls bypass
`llm_provider.py` and `eligibility_cache` entirely (direct Gemini calls
with explicit `temperature`), so repeats are genuine fresh calls, not
cache hits. Agreement is measured two ways per `(case, trial, rule)` key:
**pairwise** (% of the 3 possible pairs among 3 repeats that match) and
**unanimous** (% of rules where all 3 repeats gave the identical verdict).

**Debugging footnote:** the first two attempts to run this script via
`uv run python eval/consistency_check.py` hung indefinitely with zero CPU
usage and no network connections open. Root cause: `uv run` holds
`~/.cache/uv/.lock` for its entire process lifetime, and a long-running
dev server (`uv run streamlit run src/app.py`, left running from earlier
in this session) was still holding that lock — every subsequent `uv run`
invocation blocks on it forever, silently, with no error or timeout. This
was *not* a Gemini rate-limit issue, despite looking identical from the
outside to the rate-limit waits seen earlier in this session (stuck
progress, process alive, no error). Fixed by invoking
`.venv/bin/python3 -u eval/consistency_check.py` directly, bypassing `uv
run`'s lock entirely. Worth remembering: a "stuck, zero CPU, no errors"
Python process in this project while another `uv run ...` is active
elsewhere is this lock, not necessarily an LLM retry loop — check
`lsof -p <pid>` for `~/.cache/uv/.lock` before assuming it's rate-limiting.

**Result — temperature=0 did not improve consistency; it measured worse:**

| Condition | Rules compared | Pairwise agreement | Unanimous (3/3) agreement |
|---|---|---|---|
| Before (temperature=1, default) | 283 | **92.5%** | 89.8% |
| After (temperature=0) | 282 | **83.2%** | 75.5% |

29/283 rules disagreed across repeats at temperature=1; 69/282 disagreed
at temperature=0 — more than double. Example disagreements at
temperature=0 (verdict order = repeat 1, 2, 3):

- `NCT07059377` (exclusion) "Unable to engage in follow-up for any
  reason...": `['NOT_MET', 'NOT_MET', 'UNKNOWN']`
- `NCT07866066` (inclusion) "Body mass index (BMI) ≥ 25 kg/m² at
  screening": `['UNKNOWN', 'UNKNOWN', 'MET']`
- `NCT02947945` (inclusion) "A biopsy showing histopathological evidence
  of eosinophilic vasculitis": `['UNKNOWN', 'UNKNOWN', 'NOT_MET']`

**Read:** this is counter to the naive expectation that `temperature=0`
makes Gemini deterministic. Two honest caveats before drawing a strong
conclusion: (1) n=3 repeats per rule is a small sample — a 9-point gap
over ~870/870 pairs is unlikely to be pure noise, but it isn't a large
study either; (2) Gemini (like other hosted LLM APIs) is documented to
not guarantee full determinism even at temperature=0, due to
batching/hardware non-associativity on the serving side — `temperature=0`
narrows the *sampling* distribution to a near-point but doesn't remove
infra-level variance, and it's plausible that collapsing the sampling
distribution removes a self-correcting averaging effect on genuinely
ambiguous rules, making the model more likely to commit hard to
one of two similarly-probable readings rather than hedging. Kept
`temperature=0` anyway (it's still the more defensible default — a
tie-break that's at least trying to be deterministic beats one that
isn't even trying), but it should not be presented as "fixes
inconsistency" — it doesn't, on this measurement.

**Disagreement is well above the ~2% target in both conditions** (10.2%
of rules non-unanimous at temp=1, 24.5% at temp=0). Proposing, not
building, a mitigation:

**Proposal: disagreement → UNKNOWN check.** Call each eligibility batch
**twice** (same prompt, same temperature=0) instead of once; for each
rule, if the two verdicts disagree, store `UNKNOWN` instead of either one
(deterministic agreement is itself evidence the model isn't guessing;
disagreement is itself evidence it's at least partly guessing, regardless
of which answer happened to come back). Optionally escalate only
disagreeing rules to a 3rd tie-breaking call and take the majority,
rather than flattening straight to `UNKNOWN` — more informative, more
calls.

- *Cost, 2-call design:* exactly doubles Gemini call volume for every
  *uncached* (patient, trial) pair — a 20-trial search goes from 4 calls
  (`MAX_TRIALS_TO_CHECK=20 / BATCH_SIZE=5`) to 8. Cached repeats for a
  returning patient stay free either way, since this only affects the
  first time a given (patient, trial, model) is checked. Given this
  session's observed free-tier rate-limit pressure (searches taking
  several minutes under 429 backoff even at the current call volume),
  doubling calls roughly doubles exposure to that wait on a first search.
  Based on this measurement, ~10-25% of rules would flip to `UNKNOWN`
  under this scheme (whatever the live disagreement rate turns out to be
  with 2 calls instead of 3 — expect it to land somewhere near, but not
  identical to, the pairwise-disagreement rates measured above).
- *Cost, 3-call majority-vote design:* triples call volume (4 → 12 for a
  20-trial search); only flags `UNKNOWN` on a 3-way split (rare — a
  stronger signal, since 2/3 agreement already resolves most cases
  without discarding information), but at 3x the latency/rate-limit
  exposure of today's already-slow first-search path.
- Either design should log/report the resulting UNKNOWN-flip rate
  per release (mirroring this eval) rather than assuming the measured
  ~10-25% holds going forward — it's prompt- and model-version-dependent.

## Step 5c — polarity-free schema, reason-before-answer, double-check

Root cause for the flipped verdict in Step 5b turned out not to be
sampling temperature at all: it was **verdict polarity confusion on
exclusion rules**. The old schema asked for a direct MET/NOT_MET
verdict, which silently flips meaning depending on rule type — `NOT_MET`
is *good* news on an exclusion rule (the excluding condition doesn't
apply) but *bad* news on an inclusion rule (a requirement is unmet). The
two runs that disagreed on "Participants receiving treatment with three
glucose-lowering medications" gave nearly identical reasoning ("patient
is only on metformin monotherapy") but opposite verdicts — exactly the
shape of error this framing invites, not run-to-run randomness.

**Fix, in `eligibility_checker.py` (`RuleVerdict`, `SYSTEM_PROMPT`):**
1. The LLM now answers one polarity-free question per rule, regardless
   of rule type: *"does this statement describe the patient?"*
   (`answer`: `YES`/`NO`/`UNKNOWN`). Whether that blocks the patient is
   computed in code (`rank.py`'s new `blocks_patient()`: inclusion+`NO`
   blocks, exclusion+`YES` blocks, `UNKNOWN` never blocks) — the LLM
   never has to reason about polarity at all.
2. `reason` is declared before `answer` in `RuleVerdict`, so the JSON
   schema (and the model's generation order within it) asks for the
   reasoning before the answer — a lightweight forced chain-of-thought,
   rather than committing to an answer and rationalizing it afterward.
3. `temperature` was reverted to the model default in `llm_provider.py`
   (Step 5b measured `temperature=0` as *worse*, not better — see above;
   keeping it would have been cargo-culting a measured non-improvement).

**Re-ran `eval/consistency_check.py`** (same 5 cases × top-5 trials × 3
repeats, cache bypassed, this time with `temperature=None` i.e. model
default):

| Step | Schema | Temperature | Pairwise agreement | Unanimous (3/3) |
|---|---|---|---|---|
| 5b "before" | MET/NOT_MET | 1 (default) | 92.5% | 89.8% |
| 5b "after" | MET/NOT_MET | 0 | 83.2% | 75.5% |
| **5c** | **YES/NO/UNKNOWN** | **default** | **91.1%** | **87.3%** |

**Read:** the polarity-free schema did **not** meaningfully move the
needle either — 91.1%/87.3% is statistically indistinguishable from 5b's
"before" (92.5%/89.8%), well within noise over n=283 rules. The specific
self-contradictory flip that prompted this investigation is very likely
fixed (polarity confusion can't produce "two near-identical reasons,
opposite verdict" when there's no polarity to confuse), but it wasn't
the dominant source of the measured disagreement rate — most of the
~9-13% of rules that disagree across repeats are genuinely ambiguous
judgment calls (e.g. "eligibility to obtain BC screenings, based on ACS
guidelines" without the patient's exact age bracket stated), where the
model's own uncertainty, not a prompt-framing bug, is the cause. Example
disagreements at Step 5c: `NCT07982624`'s "Unable to consent to the
study" exclusion got `['UNKNOWN', 'NO', 'NO']`; `NCT05483283`'s
screening-age-bracket inclusion rule got `['YES', 'UNKNOWN', 'YES']`.

**Unanimous agreement (87.3%) is still under the ~95% target, so the
disagree → UNKNOWN double-call check (proposed, not built, in Step 5b) was
built.** `_check_batch()` in `eligibility_checker.py` now makes two
independent calls per batch (identical prompt) and merges via
`_merge_double_check()`: matched by `(nct_id, rule_text)`, agreeing rules
keep their answer, disagreeing rules flatten to `UNKNOWN` with a reason
noting the disagreement. If the first call fails (provider unavailable),
the batch still degrades as before; if only the *second* (confirmation)
call fails, the first call's result is used rather than discarding a
real answer over a transient hiccup in the check.

**Measured cost:** a direct timed call against `NCT07760883` (13 rules)
took **5.4s** for the double-checked result, vs. single-call runs
elsewhere in this session landing in the 2-3s range for similarly-sized
trials — roughly the expected 2x, since it's two sequential calls, not
run in parallel (parallelizing would need threading/async, not done
here to keep `llm_provider.py`'s existing retry/fallback logic
unchanged). This doubles Gemini call volume for every *uncached*
(patient, trial) pair: a 20-trial search goes from 4 calls
(`MAX_TRIALS_TO_CHECK=20 / BATCH_SIZE=5`) to 8, and doubles exposure to
the free-tier rate-limit waits already observed in this session (several
minutes under 429 backoff at the *old* call volume). Cached repeats for
a returning patient are unaffected either way — this cost is paid once
per (patient, trial, model), not per search.

## Step 5d — verdict consistency after the double-call merge

Re-ran `eval/consistency_check.py` (same 5 cases × top-5 trials × 3
repeats) with the actual production double-call merge
(`eligibility_checker._merge_double_check`) in the loop, not just raw
single calls: each of the 3 "repeats" is now itself 2 independent raw
calls merged into 1 final verdict set, so this measures (a) how often 3
*independently double-checked* final results agree with each other, and
(b) how much the merge itself shifts the UNKNOWN rate.

This run landed during a stretch of sustained `503 UNAVAILABLE` ("high
demand") responses from Gemini — visible throughout the log as repeated
`retry N/4 after ServerError` lines, occasionally exhausting the full
4-attempt budget and skipping a repeat entirely (`repeat 3/3: FAILED
(ServerError), skipping this repeat`, 4 times across the run). This
wasn't this session's own rate-limit pressure in isolation; it coincided
with the live-app test below also running against the same free-tier
quota. Skipped repeats are excluded from the agreement calculation (a
rule needs ≥2 observed repeats to compare), so the reported numbers are
based on whatever repeats did complete, not a full 3/3/3/3/3 for every
rule.

**Result:**

| Metric | Value |
|---|---|
| Final-verdict pairwise agreement (3 merged repeats) | **98.1%** |
| Final-verdict unanimous (3/3) agreement | **98.3%** |
| Rules compared | 179 |
| UNKNOWN rate before merge (pooled raw calls, both A and B) | 63.8% (672/1054) |
| UNKNOWN rate after merge | 70.4% (371/527) |

**Read:** 98.1%/98.3% is comfortably above the ~95% target set for this
step — the double-call merge (built in response to Step 5c's 87.3%
unanimous-agreement shortfall) works as intended: it doesn't make the
*individual* calls more consistent, it makes the *final* answer the app
actually uses consistent, by converting disagreement into an explicit
UNKNOWN instead of propagating whichever answer happened to land first.
The remaining 3 disagreeing rules (of 179) are all genuinely ambiguous
judgment calls under sparse patient data (e.g. a BC-screening-eligibility
rule needing an exact age bracket; a sexual-abstinence-reliability
rule), not the kind of self-contradictory flip that started this whole
investigation.

The UNKNOWN rate rising from 63.8% to 70.4% is the expected and correct
cost of this fix — it's not inflating UNKNOWN across the board, it's
converting specifically the rules the two raw calls disagreed on (which
were never reliably YES/NO to begin with, they were just inconsistently
guessing) into an honest "don't know." The baseline 63.8% is itself high
because this eval's reduced scope (top-5, not top-20, trials per case)
pulls in trials whose criteria go well beyond what these sparse test
patient descriptions state — consistent with Step 5's original
methodology notes about sparse profiles producing many genuine UNKNOWNs.

No further action proposed — the ~95% target is met, so the double-call
design doesn't need a 3rd tie-breaking call or any other escalation at
this time.

**Live-app check: 3 back-to-back uncached searches, post-double-call.**
Ran 3 distinct patients through the actual running Streamlit app
(cache cleared first, 3 different condition areas so no trial overlap):
a 55f type 2 diabetes+hypertension patient, a 45m asthma patient, and a
60f stage II HER2+ breast cancer patient.

- **Search 1** (diabetes) ran concurrently with this Step 5d script
  itself, both competing for the same free-tier quota — not a clean
  timing measurement, excluded from the numbers below. It did complete
  successfully with no degraded banner.
- **Search 2** (asthma): submitted 17:17:54, confirmed complete by
  17:23:33 — **≤339s (~5.7 min)**. No degraded banner. One trial
  (`NCT04796844`'s registry neighbor) showed "❔ Eligibility not
  checked," but that's because it has no structured eligibility
  criteria text at all (a real observational-registry edge case), not a
  provider failure — no degraded warning accompanied it.
- **Search 3** (breast cancer): submitted 17:23:55, confirmed complete
  by 17:28:07 — **≤252s (~4.2 min)**. No degraded banner; all 5 trials
  rendered with full eligibility reasoning.
- **Searches 2+3 back-to-back: ≤613s (~10.2 min) total** for two full
  uncached 20-trial searches under the new double-call pipeline.

**429s:** none observed directly in the live-app searches (no degraded
banner ever appeared, which is the user-visible signal of exhausting
both the primary and fallback model's retry budgets). **503s:** heavy
and sustained — Step 5d's own log (running at the same time as search 1)
shows dozens of `503 UNAVAILABLE` retries, several exhausting the full
4-attempt budget and skipping a repeat. The live searches themselves
rode out the same conditions via `llm_provider.py`'s existing
retry+fallback logic without ever hitting the degraded state, which is
the resilience behavior that logic was built for — but the *latency*
cost of riding out sustained 503s, now compounded by the double-call
merge's 2x base call volume, is real and visible: ~5-6 min for a single
uncached 20-trial search is roughly double what pre-double-call searches
took earlier in this session even before accounting for today's extra
503 pressure.

## Held-out test set — final pipeline, run once

**Why:** every change above was kept or reverted based on the 30 dev cases,
so the dev numbers are slightly optimistic: the pipeline was tuned to them.
A held-out set is a fresh exam the pipeline has never been tuned on. It
answers "does this generalize, or did we just fit 30 cases?"

**How it was built** (`eval/test_cases_heldout.json`, 66 cases):
- Source trials picked by a **seeded random sample**
  (`eval/sample_heldout_trials.py`, seed 20261217), not hand-picked:
  22 per condition, none overlapping the dev set's trials, skipping
  healthy-volunteer studies and criteria text under 300 or over 3,500
  characters.
- One patient written per trial, same method as the dev set: meets every
  inclusion rule, no exclusion rule, inside the age/sex limits.
  22 easy / 22 tricky / 22 edge (edge = age at a limit, or sparse details).
  Every case has exactly one expected trial.
- An automatic check confirmed all 66 patients pass their trial's age/sex
  limits and that no trial overlaps the dev set.
- The case file was **committed before the first run** (commit `da05c71`),
  so git history shows the cases weren't adjusted after seeing results.
- Run exactly once with the final pipeline (Step 1a retrieval + age/sex
  filter + MedCPT re-rank). No code was changed after the run.

**Per condition:**

| Condition | recall@5 | recall@20 | recall@50 |
|---|---|---|---|
| Type 2 diabetes | 0.318 | 0.545 | 0.636 |
| Breast cancer | 0.500 | 0.545 | 0.545 |
| Asthma | 0.364 | 0.545 | 0.818 |

**Read:**
- **No sign of overfitting.** Held-out recall@20 (0.545) is a bit *above*
  dev (0.450), not below. That's within noise: with 66 single-answer cases
  the 95% margin on recall@20 is about ±0.12, and the dev set's is wider
  still. The honest claim is "the held-out numbers match the dev numbers
  within noise", not "the system got better".
- **The bottleneck is still first-stage retrieval, confirmed on new data.**
  All 22 cases that missed the top 50 entirely were diagnosed: every target
  trial **passed** the age/sex filter, and the embedding search ranked it
  between 56th and 2,407th (21 of 22 were between 56th and 562nd). The cross-encoder
  only re-orders the top 50, so it can't rescue these. This is the same
  recall@50 ceiling found on the dev set (Step 1a). A better first-stage
  retriever is the next real lever (the optional MedCPT retriever experiment).
- **Breast cancer has the hardest first stage** (recall@50 = 0.545): it's
  ~2/3 of the index (2,444 of 3,703 trials), so a metastatic HR+ patient
  competes with hundreds of near-identical trials. Many of those would likely
  also accept the patient, so part of this "miss" is an incomplete answer key
  (each case lists only its source trial), the same effect found in the
  Step 1 diagnosis. Recall here is a lower bound.
- **Easy scored below tricky at @20/@50**, the reverse of what you'd expect.
  Not proven, but one plausible cause: the easy patients have long notes full
  of negations ("no pancreatitis, no heart failure, not on GLP-1"). Embeddings
  don't understand "no", so those words pull the patient toward trials *about*
  those conditions. Worth testing with the dev set, not by tuning on this one.
- One extreme miss, `ho_breastcancer_tricky_01` (rank 2,407): a vague patient
  ("cancer in the breast that needs chemo", France) against a trial covering
  digestive, gynecologic and breast cancers. The summary-only embedding barely
  links them.

**Rule from here on:** this set stays held out. Use the dev set for any
further changes. Re-run the held-out set only once more, at the very end,
if the retrieval code changes.
