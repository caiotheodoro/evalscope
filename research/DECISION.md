# Research status of this fork: ARCHIVE/TRACK

Dated 2026-12-02. Applies to branch `devin/research-unit-refinement` (PR #1) and to the fork as a whole.

## Question

Should this mirror of `modelscope/evalscope` become a research unit, and if so, which owner-controlled change is a
methodological contribution and not downstream framework maintenance?

## Answer

**No.** The fork tracks upstream and carries no research claim. evalscope is the work of its upstream authors; nothing
in this directory claims otherwise.

This is a recommendation recorded by the implementation agent. The repository owner has not ratified it. Until the
owner does, PR #1 stays open and unmerged, and nothing on this branch has been reverted.

## Arms

| Name | Commit | What it is |
|---|---|---|
| U0 | `9f011a55` | fork `main`, the unmodified mirror |
| O1 | `a5fa3bd0` | the owner delta, 13 files against U0 |
| U1 | `d0ec7146` | upstream `main` when the question was frozen; still upstream `main` on 2026-12-02 |

## The delta, component by component

| | Component | State against U1 | Verdict |
|---|---|---|---|
| C1 | Multiple-choice fallback reads the last standalone capital | Upstream fixed the same defect differently in #2181, before O1 was written | Superseded. Measured below |
| C2 | Question-clustered `stderr` and `ci95_*` in `mean` metadata | Absent upstream. The maintainer closed the same feature as not planned in #2013; issue #2011 and PR #2081 for it are closed unmerged | Declined upstream. A short standard-library script over the reviews file of an unmodified run gives the same numbers |
| C3 | `math_vista` expected version in one test | Still failing in U1 | A one-line test fix. Belongs upstream |
| C4 | `importorskip('torch')` on two device tests | Fixed upstream in #2185 | Superseded |
| C5 | `make test-offline` and a key-free CI job | Absent upstream | Operations, not method |

Two kill criteria of the frozen specification are met as written: upstream landed C1 and C4 first, and what survives
is only C3 and C5.

## What was measured

`negative_control/` holds the one study that scores the delta on real model replies: 192 fresh ARC-Challenge questions
(test rows 48–239), two small local models, greedy decoding, 32 new tokens, the same replies scored by each arm's own
parser. It was pre-registered before the replies existed. Every number is in `negative_control/RESULTS.md`, which
`negative_control/verify.py` regenerates from the committed replies; this file repeats none of them.

What the table shows:

- **A model that follows the answer format.** The three parsers are the same instrument: O1 and U1 differ by one
  question and the interval does not exclude zero.
- **A model that ignores the format.** O1 scores more questions correct than U1, with an interval that excludes zero.
  On the replies where O1 produces a label and U1 does not, O1 is right no more often than a uniform guess. A
  three-line rule (`T_first`) is not separated from O1. The model itself scores below both the uniform and the constant
  floor, so no parser choice makes it worth ranking.
- **Positive control.** With the `ANSWER:` marker deleted from the compliant model's replies, the same pipeline shows
  a large O1 − U1 difference. The nulls above are not a lack of power. Even there O1 does not beat `T_first`.
- **Upstream's regression reply for #2181.** O1 returns a distractor, as U0 does. U1 returns no label.

The pre-registered rule asked O1 to survive five criteria in at least one primary cell. It survives in none.

Post hoc, added after the replies were read: O1 minus "U1 with a uniform guess wherever U1 gives no label", per
question, with a question bootstrap. O1 is below that comparator in both primary cells. This row was not
pre-registered. The fill is entered at its expected value, so the interval carries question sampling only and not the
guess's own variance; read it as a floor check, not as a test.

## Limits

- Two models (135 M and 494 M parameters), one dataset, one prompt template, 32 new tokens, greedy only. No model
  above 0.5 B was run, and no reply was labelled by a person.
- C2's interval coverage was never tested on real replies. The case against C2 is prior art and upstream's decision,
  not a measurement of harm.
- U0 and U1 labels in the bundle are stored, with the sha256 of the parser file that made them. `verify.py` reruns
  them only when given a checkout of those commits. O1 is always rerun.
- Question and choice text are not in the bundle; no parser arm reads them. Row numbers and item ids are kept.

## Amendments to the frozen specification

Dated 2026-12-02, made after the negative control was read. The prior wording is quoted; it is not edited where it
was first written.

1. Gate 2. Was: "The claimed delta is absent from `U1`." Now also: and upstream has not previously declined it.
   Reason: C2 passed the letter of the gate although the maintainer had closed #2013 as not planned.
2. Kill (a). Was: "On real replies no owner arm separates from `U1` on the primary metric." Now: no owner arm
   separates both from U1 and from U1 with a random fill of its blanks, on a model that is above the uniform and
   constant floors. Reason: as written, a parser that scores below a coin can pass.
3. Gate 6. The in-tree budget for research code in `evalscope/` and `tests/` becomes zero lines. Analysis reads saved
   outputs and lives outside the package; this directory is the only exception and holds evidence, not features.

Every table that uses amendment 2 is marked post hoc.

## What the owner is asked to do

1. Close PR #1 unmerged, or state in writing that the delta stays.
2. Sync fork `main` to upstream, or archive the fork.
3. Send C3 upstream as a one-line test fix.

None of these was done by an agent.

## What would reopen the question

A change that is absent from upstream, was not declined there, is not shipped by a peer harness, cannot be replaced by
a short script over saved outputs, and changes a conclusion on real replies from a model above the floors. None is
known.

## Reproduce

```bash
python research/negative_control/verify.py          # about 20 s; exit 0 when the numbers match results.json
```

Needs this checkout importable and nothing else: no network, no model, no key.
