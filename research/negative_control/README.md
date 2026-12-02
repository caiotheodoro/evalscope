# Parser negative control: evidence bundle

Read `../DECISION.md` first. This directory is evidence for that decision. It is not part of the evalscope package,
adds no feature, and is not collected by the test suite.

| File | Content |
|---|---|
| `qwen05_t32.jsonl` | 192 replies of Qwen2.5-0.5B-Instruct, with the label each arm's parser gave. Also the labels each arm gave after the `ANSWER:` marker was deleted (positive control) |
| `smol135_t32.jsonl` | 192 replies of SmolLM2-135M-Instruct, same layout |
| `MANIFEST.json` | sha256 of each bundle file, of the reply file it was cut from, and of each arm's `multi_choices.py` |
| `verify.py` | Recomputes every number; relabels O1 with this checkout's parser |
| `results.json` | Output of `verify.py --write` |
| `RESULTS.md` | The same numbers as a table. Generated; do not edit |

Each line: `row` (index in `allenai/ai2_arc` ARC-Challenge test, revision `210d026f`), `id`, `target`, `k` (number of
choices), `reply`, `stored` (labels by arm), and for the first file `stored_nomarker`.

Replies were generated once, outside this tree, with evalscope's `SINGLE_ANSWER_TEMPLATE`, the model's chat template,
greedy decoding, 32 new tokens, on CPU. The pre-registration, the generation script and the first analysis are kept
with the campaign notes, not here; `MANIFEST.json` carries the hashes that tie this bundle to them.

`verify.py` is a second implementation of the analysis. Counts and exact tests reproduce the first analysis exactly.
Bootstrap and shuffle figures use a different random stream and agree to Monte Carlo error. The rows marked post hoc
were added after the replies were read.

The questions are from ARC (Allen Institute for AI, CC BY-SA 4.0). Question and choice text are not redistributed
here; model replies may quote fragments.
