# Grading pipeline: provenance trail

Answers enter `test_results.db` through `qa_loop.py` (KjeldChat, with the context it
was given) and `qa_loop_external.py` (external models, closed-book). Neither judges
anything: they only write the `answers` table, one row per (question, model). All
grading happens afterwards, in the stages below.

Every graded answer in `test_results.db` passes through up to three stages. Each
stage only runs when the previous one left something unsettled, so the trail is
cheap in the common case and only spends the expensive tools on genuinely contested
calls.

## 1. Three-judge panel

Every (question, model, policy, verdict_type) combination is graded independently
three times by a self-hosted Llama 3.3 70B Instruct judge (`grade_judgments.py`,
judges labeled A/B/C). Each judge's raw verdict and explanation is stored in its own
`judgments` row (`verdict`, `explanation`).

If all three agree, that verdict stands as-is — no further stage runs. This covers
the large majority of the dataset: of 21,384 total (question, model, policy,
verdict_type) groups, 19,726 (92%) were unanimous on the first pass.

## 2. Resolve via Claude

When the panel splits (not all three judges agree), `resolve_disagreements.py`
sends the question, criteria, policy, and all three judges' verdicts + reasoning to
Claude (`claude-sonnet-5`) as an overjudge. Claude either sides with one of the three
or gives its own verdict if none of them are right. That decision is written to
`resolved_verdict` / `resolved_explanation` on all three rows in the group.

Disagreement is deliberately never resolved by majority vote — a 3-way split (or
even a 2-1 split) is treated as evidence the panel was genuinely unsure, and gets an
independent second opinion rather than an arbitrary tie-break.

## 3. Manual overwriting

Some verdicts — including ones the panel unanimously agreed on — turned out to be
wrong on closer inspection (judge misapplication, wrong RAG-process label,
retrieval grabbing an off-topic passage, mis-transcribed dates, etc.). These were
caught through a mix of an automated old-Claude-vs-new-judge audit
(`meta_validate.py`, since abandoned), an interactive spot-check game
(`manual_review.py`), and direct review of specific cases. Confirmed errors were
corrected the same way stage 2 resolves disagreements: writing the corrected
verdict and a one-sentence justification to `resolved_verdict` /
`resolved_explanation` on all three judge rows for that group.

## Reading the result

Every downstream consumer (`smoketest.py`, the `plot_*.py` scripts) reads the
*effective* verdict as `COALESCE(resolved_verdict, verdict)` on any one of the
group's three rows — resolved_verdict wins whenever it's set (whether from stage 2
or stage 3), otherwise the unanimous raw verdict is used. `resolved_verdict` is
NULL only when the panel agreed and nothing overrode it (stage 1 only); it is never
left NULL for an unresolved split — as of this writing there are zero unresolved
disagreement groups left in the DB.

**Known limitation**: `resolved_verdict`/`resolved_explanation` do not record
*which* stage (2 or 3) produced them — both write to the same column. Of the 1,658
resolved groups, some were Claude's disagreement arbitration and some were manual
corrections, but that distinction isn't reconstructable from the schema alone; it
lives in this document and the session history, not in queryable form.

## Invariants

`smoketest.py` checks three consistency properties that should always hold across
policy and verdict-type boundaries:
1. A blackbox answer passing under `high_school` (the stricter policy) must also
   pass under `elementary` (strictly more lenient — Extended-level detail is never
   penalized there).
2. Contrapositive of (1).
3. A whitebox pass must also be a blackbox pass under the same policy, since both
   grade the exact same stored answer text — correctness cannot depend on whether
   the judge could see the retrieved context.

All three currently pass with zero violations.
