【2192 S6-CAL-012 匹配与排序评估指标（Precision@K / NDCG@K / 曝光集中度）】delivering / 2026-12-04

# S6-CAL-012 · Matching & ranking evaluation metrics (`cal eval-match`)

Offline evaluation script for the Membership Space Platform's resource-matching
replay. It takes a replay document (what the matcher recommended, per requirement
card) plus a relevance-label document, and writes one JSON report: ranking
quality, review adoption, and exposure concentration — each with a
cluster-bootstrap interval.

No network access, no model training, no changes to any online configuration, and
no monetary calculation. It reads two JSON files and writes one.

---

## 1. Quick start

```bash
python fixtures/generate_fixtures.py --out-dir fixtures
python -m cal.eval_match \
    --replay fixtures/replay.json \
    --labels fixtures/labels.json \
    --out sample_output/metrics.json
python -m pytest             # 94 tests (pytest.ini already carries -q; do not add another -q)
python scripts/mutcheck.py   # defect injection: 17/17 real mutants killed
```

Options: `--seed` (default `20261204`), `--resamples` (default `1000`),
`--record` (append the run to a calibration run record, see §7).

Environment: Python 3.11+ (developed and tested on 3.13.14), `numpy` 2.5.5,
`pytest` 9.2.0. Only `numpy` is needed at runtime — see `requirements.txt`.

Two runs over the same inputs write **byte-identical** files:

```
sample_output/metrics.json   sha256 b542bde1be4ff9b893ca0d0b5c28a9ce1f87ea0ec15b8d27c6be7f5af52b4c51
```

That is asserted in `tests/test_sample_output_matches_acs.py` (regenerate the
fixtures, rerun the CLI, compare sha256 with the committed file) and in
`tests/test_validation_and_cli.py` (two separate processes). It holds because
`generated_at` is echoed from the input document instead of read off the wall
clock, and because the JSON is serialised with `sort_keys=True`, `indent=2` and a
trailing newline.

---

## 2. Metric definitions

Notation: `rel(i)` is the graded relevance (integer 0…3) of the candidate at
1-based rank `i`; `K` is the cut-off (5 or 10); `n` is a count of enterprises or
cards as stated per row.

| Metric | Definition | Notes |
|---|---|---|
| `precision_at_5` | `\|{i ≤ K : rel(i) ≥ 2}\| / min(K, len)` | relevant means `rel ≥ 2` |
| `precision_at_10` | same, `K = 10` | |
| `dcg_at_10` | `Σ_{i=1..10} g(i) / d(i)`, `g = 2^rel − 1`, `d = log2(i+1)` | `d(1) = 1`, so rank 1 is not discounted |
| `idcg_at_10` | `dcg_at_10` over the card's own labels sorted descending | scored against the best ordering it could have produced with the candidates it had |
| `ndcg_at_10` | `dcg_at_10 / idcg_at_10`, **`null` when `idcg_at_10 == 0`** | see §4.1 |
| `mrr` | `1 / (rank of first relevant candidate)`, `0` if none | |
| `review_adoption_rate` | accepted / shown, over candidates with `score ≥ display_threshold`; accepted means `rel ≥ 2` | the threshold comes from the replay document, it is display policy, not a metric constant |
| `supply_coverage` | enterprises that reached a top-10 at least once / whole candidate universe | ids outside the universe count on neither side |
| `exposure_gini` | `Σ_i Σ_j \|x_i − x_j\| / (2 n² mean(x))` over the per-enterprise recommendation counts | `null` when total exposure is 0; **exactly `0.0`** when every count is equal (see §4.2) |
| `head_concentration` | exposure share of the top `max(1, ceil(0.1 n))` enterprises | ties broken by enterprise id so the head set is well defined |
| `new_member_exposure_share` | recommendations to enterprises with `0 ≤ tenure_days ≤ 90` / total recommendations | a join date *after* the snapshot is bad data, never "new" |

Aggregation policy (the ticket does not fix it, so it is fixed here and nowhere
else):

- `precision@K`, `ndcg@10`, `mrr` — **macro average over requirement cards**
  (undefined cards are dropped from the average, not zero-filled).
- `review_adoption_rate` — **pooled proportion over candidates**
  (Σ accepted / Σ shown).
- the four exposure metrics — **one set-level statistic over the replay**,
  because concentration is a property of the set, not of a card.

Named constants live in one place, `cal/metrics.py`:

```
RELEVANT_AT = 2   K_SHORT = 5   K_LONG = 10   NEW_MEMBER_DAYS = 90
HEAD_SHARE = 0.10  MIN_SUBGROUP_CARDS = 30   MAX_GRADED_REL = 9
```

`MAX_GRADED_REL` is a sanity bound, not the label scale: the fixtures use 0…3, and
the bound exists so a label document that drifted into scores or ids fails loudly
instead of feeding an exponential gain function.

---

## 3. Inputs

`replay.json`

```json
{
  "policy_version": "replay-fictional-v1",
  "generated_at": "2026-11-30T00:00:00+08:00",
  "snapshot_date": "2026-11-30",
  "display_threshold": 0.45,
  "enterprises": [{"enterprise_id": "ent-0000", "joined_on": "2026-03-04"}],
  "cards": [
    {"card_id": "card-0000", "requirement_type": "supply",
     "ranked": [{"enterprise_id": "ent-0007", "score": 0.92}]}
  ]
}
```

`labels.json`

```json
{"labels": {"card-0000": {"ent-0007": 3, "ent-0012": 0}}}
```

Validation is deliberately loud (`validate_documents`): a missing
`cards` / `display_threshold` / `snapshot_date` / `enterprises`, a card without
`requirement_type` or `ranked`, duplicate `card_id`s, any card with no labels, or
a recommended id that is not in the candidate universe all raise `ValueError` and
exit non-zero. A metric computed over a document that silently lost its labels is
worse than no metric: it looks like evidence.

`joined_on` is the exception — a missing join date is recorded under
`data_quality.enterprises_without_join_date` and reported, not crashed on and not
treated as tenure 0 (which would count the enterprise as brand new).

---

## 4. Three policy decisions the acceptance criteria turn on

### 4.1 `idcg == 0` → `null`, not `0`

`gain(0) = 0`, so a card whose labels are all zero has `idcg = 0`. Reporting
`0.0` there would put a "perfect zero" into the macro average and drag the mean
down for reasons that have nothing to do with ranking quality. The report returns
`null`, drops the card from the NDCG average, and counts it separately as
`counts.cards_with_no_relevant_label`.

Precise wording: `idcg` is zero **iff every label on the card has gain 0**, i.e.
every relevance is 0. A single `rel = 1` label already has gain 1 and makes the
card scorable — `tests/test_ndcg_hand_computed.py` pins both sides.

### 4.2 Perfectly uniform exposure → Gini exactly `0.0`

AC2 is asserted as an identity (`== 0.0`), not a tolerance, because the report
prints whatever the function returns.

Where the numerical hazard actually is — established by measuring, not assumed:

- the O(n²) double-sum definition in `cal/metrics.py` is **already exactly 0** on
  a uniform vector: every `|x_i − x_j|` term is itself 0, nothing cancels. Its
  early return is a statement of intent and an O(n) short-circuit.
- the O(n log n) closed form `gini_sorted` in `cal/bootstrap.py` — the one the
  point estimate and all 1,000 bootstrap draws actually call — **is** a
  difference of nearly equal terms. Without its guard it returns
  `±2.220446049250313e-16` on uniform vectors whose counts are not integers
  (`[1/3] * 7` → `-2.2e-16`, a *negative* Gini). The current pipeline feeds it
  integer counts, where the cancellation happens to be exact, so the defect is
  latent rather than visible; the guard is there so it stays latent.

So AC2 is enforced on both implementations and on the report object itself
(`test_report_level_gini_is_exactly_zero_for_a_uniform_replay`) — guarding only a
helper the report never calls would prove nothing, and mutation testing caught
exactly that mistake (`gini_definition_guard_removed` is recorded as an
*equivalent* mutant: removing it changes nothing observable).

An all-zero vector returns `null` — there is no exposure to be unequal, so any
number would be fabricated. And counts that are equal only up to float noise
(`0.3` vs `0.1+0.2`) are not uniform in the sense AC2 means; compare Gini against
a tolerance in your own code, never `== 0`, unless the vector really is exactly
equal.

### 4.3 A subgroup under 30 cards emits its size only

```json
"demand": {"n": 29, "metrics": null, "note": "sample size below the reporting threshold"}
```

The key set is exactly `{n, metrics, note}` — no interval fields, no metric
fields. A partial number under a 29-card group is exactly what the ticket forbids,
and a report that kept the keys but nulled the values would still tempt a reader
into quoting a range built on 29 cards. `tests/test_small_subgroup_reports_count_only.py`
asserts 29 vs 30 by key set, and that the boundary is **card count**, not candidate
count (29 cards × 10 candidates each is still a small group).

The shipped sample keeps `demand` at 29 cards for this reason: AC3 names the demand
segment, so the file the reviewer opens has to demonstrate that sentence.

One choice inside the ≥30 branch, stated because it is visible in the numbers: a
subgroup's exposure metrics are computed over **that subgroup's cards** but
against the **whole candidate universe** from the replay. Coverage therefore
answers "what share of all supply did this requirement type reach", not "what
share of the candidates this type saw". The two readings differ whenever a
subgroup recommends only part of the pool, and the former is the one the ticket's
wording ("all candidate enterprises") names.

---

## 5. Bootstrap intervals

- resampling unit: the **requirement card**, never the row. Candidates inside one
  card share a query and a candidate set, so treating each candidate as an
  independent draw would understate the interval by roughly √(list length).
- 1,000 draws, percentile interval at 2.5 / 97.5.
- one seed: `numpy.random.Generator(PCG64(20261204))`, a **fresh generator per
  metric**, so one metric's draw count cannot shift the stream the next metric
  draws from — the intervals do not move when a metric is added.
- `seed` and `resamples` are threaded into every bootstrap call and echoed into
  the output. (`--seed 1` really changes the intervals;
  `tests/test_bootstrap_determinism.py` guards this.)

### 5.1 Why an exposure interval can miss its own point estimate

Every metric block carries three fields:

```json
"exposure_gini": {"value": 0.1441, "ci95": {"lo": 0.1701, "hi": 0.2296}, "bootstrap_mean": 0.1989}
```

In the shipped sample, `exposure_gini` and `head_concentration` have intervals
that **do not contain** their own point estimate. That is not a bug in the
implementation; it is a property of bootstrap resampling applied to a *set-level*
statistic. Resampling a card with replacement duplicates its whole candidate list,
which concentrates exposure on that card's enterprises, so the resampling
distribution sits above the value computed once over the replay. On a two-card /
three-enterprise example the bias is exactly derivable
(`tests/test_bootstrap_determinism.py`):

| draw (c1,c2) | probability | Gini | head | coverage |
|---|---|---|---|---|
| (c1,c1) | 1/4 | 2/3 | 1 | 1/3 |
| (c1,c2) | 1/4 | 1/3 | 1/2 | 2/3 |
| (c2,c1) | 1/4 | 1/3 | 1/2 | 2/3 |
| (c2,c2) | 1/4 | 2/3 | 1 | 1/3 |
| expectation | | **1/2** | **3/4** | **1/2** |
| point estimate over the replay | | 1/3 | 1/2 | 2/3 |

Rather than hide that, the report publishes `bootstrap_mean` next to the interval
so the gap is measurable. For the card-level metrics (macro and pooled) the
bootstrap is unbiased, and the tests assert the interval does bracket the point
estimate there. Practical reading: compare the *card-level* intervals across
replays; treat the exposure intervals as scale, not as a hypothesis test.

---

## 6. Output shape

```json
{
  "policy_version": "cal-eval-match-v1",
  "generated_at": "…echoed from the replay document…",
  "seed": 20261204, "resamples": 1000,
  "thresholds": {"relevant_at": 2, "display_threshold": 0.45,
                 "new_member_days": 90, "head_share": 0.1, "min_subgroup_cards": 30},
  "counts": {"cards": 94, "candidate_enterprises": 60, "truncated_at_5": 0,
             "truncated_at_10": 56, "cards_with_no_relevant_label": 5,
             "shown_candidates": 549, "accepted_candidates": 260},
  "global":   {"<metric>": {"value": …, "ci95": {"lo": …, "hi": …}, "bootstrap_mean": …}},
  "subgroups": {"<requirement_type>": {"n": …, "metrics": {…} } },
  "data_quality": {"enterprises_without_join_date": [], "join_date_after_snapshot": []},
  "cards": [{"card_id": "…", "requirement_type": "…", "ranked_length": 6,
             "truncated_at_5": false, "truncated_at_10": true,
             "precision_at_5": …, "precision_at_10": …,
             "ndcg_at_10": …, "dcg_at_10": …, "idcg_at_10": …,
             "mrr": …, "shown_candidates": …, "accepted_candidates": …,
             "relevant_labels": …}]
}
```

`dcg_at_10` and `idcg_at_10` are in the per-card rows on purpose: a pair of
compensating errors in the discount function would still produce the right NDCG
*ratio*, so the ratio alone cannot prove the implementation. `truncated_at_5/10`
counts how often a ranked list was shorter than the cut-off — precision there is
scored against the length it actually has, since padding the denominator with
candidates that were never shown would credit the system for slots it did not use.

---

## 7. Hooking up to the calibration run record

`--record` appends one row per run to the in-process `LocalRunRecord` double
(report sha256, seed, resample count, card counts) and rejects any state other
than `pending_review`. The flag takes **no argument**: the real run-record table
belongs to another ticket, so this package ships the port plus a local double,
not a file format. Wiring `RunRecordPort` to that table is the integration
point; `--record path/to/runs.jsonl` does not exist and fails to parse.

The point of the state check is that a run which has already been reviewed
cannot be overwritten by a rerun with a better seed.

---

## 8. Out of scope (as proposed)

- No re-running of the matching engine and no ranking model: this consumes an
  existing replay.
- No UI, no dashboard, no changes to online ranking configuration.
- No monetary or quota calculation.
- No relevance labelling tooling — labels are an input.

## 9. Acceptance criteria → tests

| AC | Where |
|---|---|
| 1. NDCG@10 matches hand calculations on 3 hand-built samples | `tests/test_ndcg_hand_computed.py` — per-rank gain/discount tables derived with 60-digit `Decimal` arithmetic, asserted at 1e-12 including the DCG/IDCG intermediates; plus `tests/test_hand_sample_end_to_end.py` for a 3-card fixture carried through every metric |
| 2. Perfectly uniform exposure → Gini 0 | `tests/test_gini_uniform_is_zero.py` — `== 0.0` identity (not an approximate compare), plus hand vectors `2/9`, `16/45`, `4/5`, and the two-implementation cross-check |
| 3. Demand segments under 30 samples output the sample count only | `tests/test_small_subgroup_reports_count_only.py` (29 vs 30 by key set, card-count boundary) and `tests/test_sample_output_matches_acs.py` (the shipped `demand` block) |

---

## 10. How these numbers were verified

Three rules, applied throughout:

1. **Expected values never come from the implementation under test.** The NDCG
   tables in `tests/test_ndcg_hand_computed.py` were worked out rank by rank with
   60-digit `Decimal` arithmetic and written into the test as literals; the same
   for every Gini, coverage, head and share value in the other modules. Where two
   implementations exist (double-sum vs closed-form Gini, matrix exposure frame
   vs dictionary path), the test asserts they agree — a cross-check, not a
   self-proof.
2. **Tests must be able to fail.** `scripts/mutcheck.py` injects 18 single-line
   defects into `cal/` and reruns the suite: 17 are killed, and the 1 survivor is
   labelled `equivalent` on purpose (removing the double sum's early return
   changes nothing observable — see §4.2). Recording it, rather than quietly
   dropping it, is what stops the next reader from reading a false clean sheet.
   Raw per-mutant output: `audit/mutcheck.json`.
3. **Claims in this README are re-runnable.** The sha256 in §1 is asserted by a
   test that regenerates the fixtures and reruns the CLI in a fresh process
   directory. The exposure-bias table in §5.1 is asserted numerically in
   `tests/test_bootstrap_determinism.py`. If a number here drifts, a test goes
   red.

Raw material, so no number above has to be trusted on words alone:

- `audit/test-run.txt` — the pytest command and its unedited output (94 passed).
- `audit/mutcheck.json` — per-mutant verdicts for the 18 injected defects.
- `audit/run_a.stdout` / `audit/run_b.stdout` / `audit/run_b.json` — two separate
  CLI processes over the same fixtures; the reports are byte-identical, and
  `sample_output/metrics.json` carries sha256 `b542bde1…` (§1).
- `audit/DELIVERABLES.md` — ticket deliverables and scope metrics copied line by
  line, each with the file/test that discharges it, plus the reverse read of
  anything the repo ships beyond what was asked.

Every enterprise id (`ent-0042`), card id (`card-0042`) and
date in `fixtures/` is synthetic and generated by the checked-in script —
`python fixtures/generate_fixtures.py` reproduces the files byte for byte, so a
reviewer never has to trust a committed blob.
