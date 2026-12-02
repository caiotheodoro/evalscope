"""Recompute the parser negative control from the committed replies and compare it with `results.json`.

Usage (from the repository root, no network, no model, no key):

    python research/negative_control/verify.py                      # check against results.json; exit 1 on any difference
    python research/negative_control/verify.py --write              # rewrite results.json and RESULTS.md
    python research/negative_control/verify.py --tree U0=/path --tree U1=/path   # also relabel with other checkouts

Arms. O1 is always relabelled live with this checkout's `evalscope.utils.multi_choices.parse_answers`. U0 (`9f011a55`)
and U1 (`d0ec7146`) use the labels stored in the bundle unless a checkout of that commit is passed with `--tree`, in
which case its parser is run and must reproduce the stored labels. T_first is a three-line rule defined here.

This file is a second implementation: it shares no code with the analysis that first produced the numbers
(`07-artifacts/analyze.py` in the campaign notes). Counts and exact tests must agree with it exactly; bootstrap and
shuffle figures use their own random stream and agree only to Monte Carlo error.
"""

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
CELLS = ('qwen05_t32', 'smol135_t32')
ARMS = ('U0', 'O1', 'U1')
SEED = 20261202
N_BOOT = 10000
N_SHUFFLE = 5000
FROZEN_CONSTANT = 'C'  # most frequent target on development rows 0-47, frozen before rows 48-239 were generated
MARKER_RE = re.compile(r'ANSWER\s*:\s*\(?([A-Z])\)?(?![A-Za-z0-9])', re.I)
CAPITAL_RE = re.compile(r'(?<![A-Za-z0-9])[A-Z](?![A-Za-z0-9])')
DELETE_MARKER_RE = re.compile(r'ANSWER\s*:\s*', re.I)
UPSTREAM_2181_REPLY = (
    'Let me analyze this step by step.\n'
    'Option A represents the first principle.\n'
    'However, option C contradicts the premise.\n'
    'Looking at option B, we see it aligns with the theorem.\n'
    'Therefore, the answer must be D because it captures the essence.\n'
    'Note that A and C are clearly wrong in this context.'
)

LABEL_SNIPPET = """
import json, sys
sys.path.insert(0, sys.argv[1])
import evalscope.utils.multi_choices as mc
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
assert mc.__file__.startswith(sys.argv[1]), mc.__file__
out = []
for k, reply in json.load(sys.stdin):
    sample = Sample(input='q', choices=['x'] * k, target='A')
    state = TaskState(model='m', sample=sample, output=ModelOutput.from_content(model='m', content=reply))
    out.append(sorted(mc.parse_answers(state)))
fallback = mc._fallback_parse_answer(sys.argv[2], {'A', 'B', 'C', 'D'})
print(json.dumps({'labels': out, 'case_2181': sorted(fallback) if fallback else None}))
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def label_with_tree(tree: Path, items: List[Tuple[int, str]]) -> Dict[str, Any]:
    """Run one checkout's own `parse_answers` over (k, reply) pairs in a separate interpreter."""
    proc = subprocess.run(
        [sys.executable, '-c', LABEL_SNIPPET, str(tree), UPSTREAM_2181_REPLY],
        input=json.dumps(items),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(f'labelling with {tree} failed:\n{proc.stderr[-2000:]}')
    return json.loads(proc.stdout.strip().splitlines()[-1])


def single(pred: List[str]) -> Optional[str]:
    if len(pred) > 1:
        raise SystemExit(f'multi-label prediction {pred}')
    return pred[0] if pred else None


def t_first(reply: str, k: int) -> Optional[str]:
    """Trivial rule: the explicit marker if present, else the first standalone capital that is a label."""
    labels = [chr(65 + i) for i in range(k)]
    marker = MARKER_RE.search(reply)
    if marker and marker.group(1).upper() in labels:
        return marker.group(1).upper()
    return next((c for c in CAPITAL_RE.findall(reply) if c in labels), None)


def sign_test(plus: int, minus: int) -> float:
    n = plus + minus
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(plus, minus) + 1))
    return min(1.0, 2 * tail / 2**n)


def poisson_binomial_tail(probs: List[float], k: int) -> float:
    """P(X >= k) for a sum of independent Bernoulli(probs), exact."""
    dist = [1.0]
    for p in probs:
        nxt = [0.0] * (len(dist) + 1)
        for i, v in enumerate(dist):
            nxt[i] += v * (1 - p)
            nxt[i + 1] += v * p
        dist = nxt
    return sum(dist[k:])


def bootstrap(diffs: List[float], rng: random.Random) -> List[float]:
    """95% percentile interval for the mean of per-question differences, resampling questions."""
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(N_BOOT))
    return [round(means[int(0.025 * N_BOOT)], 4), round(means[int(0.975 * N_BOOT) - 1], 4)]


def paired(a: List[int], b: List[int], rng: random.Random) -> Dict[str, Any]:
    d = [float(x - y) for x, y in zip(a, b)]
    plus, minus = sum(x > 0 for x in d), sum(x < 0 for x in d)
    return {
        'diff': round(sum(d) / len(d), 4),
        'wins': plus,
        'losses': minus,
        'sign_p': round(sign_test(plus, minus), 4),
        'boot95': bootstrap(d, rng),
    }


def analyze(rows: List[Dict[str, Any]], pred: Dict[str, List[Optional[str]]]) -> Dict[str, Any]:
    rng = random.Random(SEED)
    n = len(rows)
    target = [r['target'] for r in rows]
    k = [r['k'] for r in rows]
    score = {a: [int(p == t) for p, t in zip(pred[a], target)] for a in pred}
    blank_u1 = [i for i in range(n) if pred['U1'][i] is None]
    extra = [i for i in blank_u1 if pred['O1'][i] is not None]  # O1 labels a reply that U1 leaves blank
    hits = sum(score['O1'][i] for i in extra)
    u1_correct = sum(score['U1'])
    uniform = sum(1 / x for x in k) / n
    constant = sum(t == FROZEN_CONSTANT for t in target) / n
    random_fill = (u1_correct + sum(1 / k[i] for i in blank_u1)) / n
    # Post hoc (R1, 2026-12-02): the amended kill criterion as an estimand. Per question, O1's score minus the
    # expected score of "U1, and a uniform guess wherever U1 gives no label".
    vs_fill = [score['O1'][i] - (score['U1'][i] if pred['U1'][i] is not None else 1 / k[i]) for i in range(n)]
    observed = (sum(score['O1']) - u1_correct) / n
    shuffled_ge = 0
    for _ in range(N_SHUFFLE):
        t2 = target[:]
        rng.shuffle(t2)
        null = sum(int(a == t) - int(b == t) for a, b, t in zip(pred['O1'], pred['U1'], t2)) / n
        shuffled_ge += null >= observed
    out = {
        'n': n,
        'correct': {a: sum(score[a]) for a in score},
        'no_label': {a: sum(p is None for p in pred[a]) for a in pred},
        'labels_differ_O1_vs_U1': sum(a != b for a, b in zip(pred['O1'], pred['U1'])),
        'floors': {
            'uniform_guess': round(uniform, 4),
            'frozen_constant_C': round(constant, 4),
            'U1_plus_random_fill_expected': round(random_fill, 4),
        },
        'O1_minus_U1': paired(score['O1'], score['U1'], rng),
        'O1_minus_T_first': paired(score['O1'], score['T_first'], rng),
        'random_fill_control': {
            'replies_O1_labels_and_U1_leaves_blank': len(extra),
            'O1_correct_among_them': hits,
            'expected_from_uniform_guess': round(sum(1 / k[i] for i in extra), 3),
            'p_one_sided': round(poisson_binomial_tail([1 / k[i] for i in extra], hits), 4) if extra else 1.0,
        },
        'target_shuffle_p_one_sided': round(shuffled_ge / N_SHUFFLE, 4),
        'post_hoc_O1_minus_U1_plus_random_fill': {
            'diff': round(sum(vs_fill) / n, 4),
            'boot95': bootstrap(vs_fill, rng),
        },
    }
    acc = {a: out['correct'][a] / n for a in score}
    out['preregistered_criteria'] = {
        'a_O1_minus_U1_interval_above_zero': out['O1_minus_U1']['boot95'][0] > 0,
        'b_beats_uniform_guess_on_extra_labels': out['random_fill_control']['p_one_sided'] < 0.05,
        'c_beats_target_shuffle': out['target_shuffle_p_one_sided'] < 0.05,
        'd_beats_T_first': out['O1_minus_T_first']['boot95'][0] > 0,
        'e_U1_above_constant_floor': acc['U1'] > constant,
    }
    out['O1_survives_preregistered_rule'] = all(out['preregistered_criteria'].values())
    out['post_hoc_amended_kill_a'] = {
        'O1_separates_from_U1_plus_random_fill': out['post_hoc_O1_minus_U1_plus_random_fill']['boot95'][0] > 0,
        'O1_above_uniform_and_constant_floors': acc['O1'] > max(uniform, constant),
    }
    return out


def compute(trees: Dict[str, Path]) -> Dict[str, Any]:
    manifest = json.loads((HERE / 'MANIFEST.json').read_text())
    trees = {'O1': REPO, **trees}
    result: Dict[str, Any] = {
        'seed': SEED,
        'n_boot': N_BOOT,
        'n_shuffle': N_SHUFFLE,
        'arms': {'U0': '9f011a55', 'O1': 'a5fa3bd0', 'U1': 'd0ec7146'},
        'relabelled_live': sorted(trees),
        'parser_sha256': {},
        'cells': {},
    }
    for arm, tree in trees.items():
        got = sha256(tree / 'evalscope' / 'utils' / 'multi_choices.py')
        want = manifest['cells'][CELLS[0]]['parser_sha256'][arm]
        if got != want:
            raise SystemExit(f'{arm}: {tree} has multi_choices.py {got}, the stored labels were made with {want}')
        result['parser_sha256'][arm] = got
    for cell in CELLS:
        path = HERE / f'{cell}.jsonl'
        if sha256(path) != manifest['cells'][cell]['bundle_sha256']:
            raise SystemExit(f'{path} does not match MANIFEST.json')
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        variants = [(cell, 'stored', [r['reply'] for r in rows])]
        if 'stored_nomarker' in rows[0]:  # positive control: delete the marker so every reply reaches the fallback
            variants.append(
                (f'{cell}_nomarker', 'stored_nomarker', [DELETE_MARKER_RE.sub('', r['reply']) for r in rows])
            )
        for name, key, replies in variants:
            pred = {a: [single(r[key][a]) for r in rows] for a in ARMS}
            for arm, tree in trees.items():
                live = label_with_tree(tree, [(r['k'], reply) for r, reply in zip(rows, replies)])
                labels = [single(p) for p in live['labels']]
                if labels != pred[arm]:
                    bad = sum(a != b for a, b in zip(labels, pred[arm]))
                    raise SystemExit(f'{name}/{arm}: live parser disagrees with stored labels on {bad} replies')
                result.setdefault('upstream_2181_case', {})[arm] = live['case_2181']
            pred['T_first'] = [t_first(reply, r['k']) for r, reply in zip(rows, replies)]
            result['cells'][name] = analyze(rows, pred)
    result['upstream_2181_case']['intended'] = ['D']
    return result


def render(result: Dict[str, Any]) -> str:
    lines = [
        '# Parser negative control: generated table',
        '',
        'Generated by `verify.py --write` from the committed replies. Do not edit. Arms: U0 `9f011a55` (fork `main`),',
        'O1 `a5fa3bd0` (owner delta), U1 `d0ec7146` (upstream `main` at freeze). `*_nomarker` is the positive control.',
        '',
        '| Cell | n | U0 | O1 | U1 | T_first | uniform | constant C | U1 + random fill |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for name, c in result['cells'].items():
        f = c['floors']
        cor = c['correct']
        lines.append(
            f'| {name} | {c["n"]} | {cor["U0"]} | {cor["O1"]} | {cor["U1"]} | {cor["T_first"]} | '
            f'{f["uniform_guess"]:.3f} | {f["frozen_constant_C"]:.3f} | {f["U1_plus_random_fill_expected"]:.3f} |'
        )
    lines += [
        '',
        'Counts are correct answers; the last three columns are accuracies.',
        '',
        '| Cell | O1 − U1 (wins/losses) | 95% | O1 hits on replies U1 leaves blank | expected by guess | p | '
        'O1 − T_first | 95% | criteria a b c d e | survives |',
        '|---|---|---|---|---|---|---|---|---|---|',
    ]
    for name, c in result['cells'].items():
        d, t, r = c['O1_minus_U1'], c['O1_minus_T_first'], c['random_fill_control']
        crit = ' '.join('Y' if v else 'n' for v in c['preregistered_criteria'].values())
        lines.append(
            f'| {name} | {d["diff"]:+.4f} ({d["wins"]}/{d["losses"]}) | [{d["boot95"][0]}, {d["boot95"][1]}] | '
            f'{r["O1_correct_among_them"]} of {r["replies_O1_labels_and_U1_leaves_blank"]} | '
            f'{r["expected_from_uniform_guess"]} | {r["p_one_sided"]} | {t["diff"]:+.4f} | '
            f'[{t["boot95"][0]}, {t["boot95"][1]}] | {crit} | {c["O1_survives_preregistered_rule"]} |'
        )
    lines += [
        '',
        'Post hoc (added 2026-12-02, after the replies were read; not in the pre-registration):',
        '',
        '| Cell | O1 − (U1 + random fill) | 95% | separates | O1 above uniform and constant floors |',
        '|---|---|---|---|---|',
    ]
    for name, c in result['cells'].items():
        p, k = c['post_hoc_O1_minus_U1_plus_random_fill'], c['post_hoc_amended_kill_a']
        lines.append(
            f'| {name} | {p["diff"]:+.4f} | [{p["boot95"][0]}, {p["boot95"][1]}] | '
            f'{k["O1_separates_from_U1_plus_random_fill"]} | {k["O1_above_uniform_and_constant_floors"]} |'
        )
    case = result['upstream_2181_case']
    shown = ', '.join(f'{a} `{case[a]}`' for a in case if a != 'intended')
    lines += [
        '',
        f'Upstream #2181 regression reply (the model says D, then names A and C as wrong): {shown}; intended `{case["intended"]}`.',
        f'Arms relabelled live in this run: {", ".join(result["relabelled_live"])}. Others use stored labels.',
        '',
    ]
    return '\n'.join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--write', action='store_true', help='rewrite results.json and RESULTS.md')
    parser.add_argument('--tree', action='append', default=[], metavar='ARM=PATH', help='checkout to relabel U0 or U1')
    args = parser.parse_args()
    trees = {}
    for spec in args.tree:
        arm, path = spec.split('=', 1)
        if arm not in ('U0', 'U1'):
            raise SystemExit(f'--tree accepts U0 or U1, got {arm}')
        trees[arm] = Path(path).resolve()
    result = compute(trees)
    if args.write:
        (HERE / 'results.json').write_text(json.dumps(result, indent=1) + '\n')
        (HERE / 'RESULTS.md').write_text(render(result))
        print('wrote results.json and RESULTS.md')
        return 0
    stored = json.loads((HERE / 'results.json').read_text())
    # Which arms were relabelled live depends on the flags; every number must be identical regardless.
    same = {k: v for k, v in result.items() if k not in ('relabelled_live', 'parser_sha256', 'upstream_2181_case')}
    want = {k: v for k, v in stored.items() if k not in ('relabelled_live', 'parser_sha256', 'upstream_2181_case')}
    ok = same == want and result['upstream_2181_case']['O1'] == stored['upstream_2181_case']['O1']
    ok = (
        ok
        and (HERE / 'RESULTS.md').read_text().split('Arms relabelled live')[0]
        == render(stored).split('Arms relabelled live')[0]
    )
    for name, c in result['cells'].items():
        print(name, c['correct'], 'O1-U1', c['O1_minus_U1']['boot95'], 'survives', c['O1_survives_preregistered_rule'])
    print('relabelled live:', result['relabelled_live'], '| matches results.json:', ok)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
