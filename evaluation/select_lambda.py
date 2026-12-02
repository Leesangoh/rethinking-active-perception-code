#!/usr/bin/env python3
"""Choose the Atanasov-style planner's lambda on the validation manifest.

Each sweep run is scored with the per-question verdicts of scoring.py on the manifest questions that every run
answered. Selection rule: every run must answer at least 95% of the manifest; the chosen
lambda has the best macro accuracy on the common questions, and ties go to fewer rounds per question. Scores are
compared at the printed precision (macro to 0.01, rounds to 0.1).

usage: select_lambda.py --manifest manifests/val_84.jsonl LAMBDA=RESULTS_DIR [LAMBDA=RESULTS_DIR ...] [--output OUT.json]
"""
import argparse
import collections
import json

import scoring

MIN_COVERAGE = 0.95


def cost(run):
    """question key -> (rounds, selector minutes) from the answer files' histories."""
    out = {}
    for f, d in scoring.answer_records(run):
        h = d.get('history') or []
        sec = sum(((x.get('selector') or {}).get('cost') or {}).get('seconds', 0) for x in h)
        out[scoring.question_key(d, f)] = (len(h), sec / 60)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--output', help='write the scores and the choice as JSON to this path')
    ap.add_argument('runs', nargs='+', metavar='LAMBDA=RESULTS_DIR')
    a = ap.parse_args()
    want = scoring.load_manifest(a.manifest)
    arms = {}
    for spec in a.runs:
        lam, sep, run = spec.partition('=')
        if not (sep and lam and run):
            raise SystemExit('expected LAMBDA=RESULTS_DIR, got ' + spec)
        arm = scoring.load_verdicts(run)
        arms[(float(lam), run)] = {k: v for k, v in arm.items() if k in want}
    common = set(want).intersection(*arms.values())
    print(f'{len(want)} manifest questions; common answered by all {len(arms)} runs: {len(common)}')
    rows = []
    for (lam, run), arm in arms.items():
        c = cost(run)
        by = collections.defaultdict(lambda: [0, 0])
        for k in common:
            by[want[k]][0] += 1
            by[want[k]][1] += arm[k][0]
        micro = 100 * sum(ok for _, ok in by.values()) / max(1, len(common))
        macro = sum(100 * ok / n for n, ok in by.values()) / max(1, len(by))
        rounds = sum(c[k][0] for k in common if k in c) / max(1, len(common))
        minutes = sum(c[k][1] for k in common if k in c) / max(1, len(common))
        print(f'lambda={lam:g}: answered {len(arm)}/{len(want)}  micro {micro:6.2f}  macro {macro:6.2f}  '
              f'rounds {rounds:4.1f}  selector min/q {minutes:5.1f}')
        rows.append({'lambda': lam, 'answered': len(arm), 'total': len(want), 'micro': round(micro, 2),
                     'macro': round(macro, 2), 'rounds': round(rounds, 1)})
    incomplete = [r for r in rows if r['answered'] < MIN_COVERAGE * r['total']]
    if incomplete:
        raise SystemExit(f'incomplete sweep (coverage below {MIN_COVERAGE:.0%}): {incomplete}')
    best = max(rows, key=lambda r: (r['macro'], -r['rounds']))
    print(f"chosen lambda = {best['lambda']:g}")
    if a.output:
        with open(a.output, 'w') as f:
            json.dump({'rule': 'best macro on common validation questions; ties -> fewer rounds',
                       'common_questions': len(common), 'runs': rows, 'chosen': best}, f, indent=1)
            f.write('\n')


if __name__ == '__main__':
    main()
