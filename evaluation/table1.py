#!/usr/bin/env python3
"""Table 1: accuracy and mean cost of exploration strategies on the test manifest.

Accuracy uses the per-question verdicts of scoring.py on the manifest questions; a question without an answer counts
as wrong (macro over the manifest's tasks, micro over all manifest questions).
Costs are means over the answer files of manifest questions:
  executed actions  history entries whose action_result.handled is true and whose action is not a stop; entries
                    without an action_result (the forced final choice) are not environment actions
  model time (s)    wall_seconds of every attempt of every model call in the episode, each call id once (per-round
                    and final calls, retries included), plus the selector's own model time: Atanasov-style option
                    scoring (cost.scoring_seconds), Explore-EQA semantic scoring (cost.semantic_seconds) and the
                    VG-AVS policy call (cost.seconds). Rendering, previews and environment execution are excluded.
  previews          candidate_renders summed over the episode (simulator previews before acting)

usage: table1.py --manifest manifests/test_758.jsonl NAME=RESULTS_DIR [NAME=RESULTS_DIR ...]
"""
import argparse
import collections

import scoring

STOP = {'stop', 'submit', None}


def call_seconds(groups):
    """Each model call once: the answer's top-level list and the per-round lists repeat the same call ids."""
    calls = {}
    for group in groups:
        for c in group or []:
            calls.setdefault(c.get('call_id'), c)
    return sum(a.get('wall_seconds') or 0 for c in calls.values() for a in c.get('attempts') or [])


def selector_model_seconds(cost, name):
    if name == 'entropy_lookahead':
        return cost.get('scoring_seconds', 0)
    if name == 'explore_eqa':
        return cost.get('semantic_seconds', 0)
    if name == 'vg_avs':
        return cost.get('seconds', 0)
    return 0


def episode_cost(d):
    """(executed actions, model seconds, candidate previews) of one answer record."""
    h = d.get('history') or []
    actions = sum(1 for x in h if (x.get('action_result') or {}).get('handled') and x.get('action') not in STOP)
    seconds = call_seconds([d.get('model_calls')] + [x.get('model_calls') for x in h])
    previews = 0
    for x in h:
        s = x.get('selector') or {}
        cost = s.get('cost') or {}
        seconds += selector_model_seconds(cost, s.get('name'))
        previews += cost.get('candidate_renders', 0)
    return actions, seconds, previews


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--manifest', required=True)
    ap.add_argument('runs', nargs='+', metavar='NAME=RESULTS_DIR')
    a = ap.parse_args()
    want = scoring.load_manifest(a.manifest)
    n_task = collections.Counter(want.values())
    print(f'{len(want)} questions, {len(n_task)} tasks; missing answers count as wrong')
    print(f"{'row':28s} {'answered':>9s} {'macro':>6s} {'micro':>6s} {'actions':>8s} {'model s':>8s} {'previews':>9s}")
    for spec in a.runs:
        name, sep, run = spec.partition('=')
        if not (sep and name and run):
            raise SystemExit('expected NAME=RESULTS_DIR, got ' + spec)
        arm = scoring.load_verdicts(run)
        ok = collections.Counter()
        answered = 0
        for k, task in want.items():
            if k in arm:
                answered += 1
                ok[task] += arm[k][0]
        macro = 100 * sum(ok[t] / n for t, n in n_task.items()) / len(n_task)
        micro = 100 * sum(ok.values()) / len(want)
        costs = [episode_cost(d) for f, d in scoring.answer_records(run) if scoring.question_key(d, f) in want]
        m = lambda i: sum(c[i] for c in costs) / max(1, len(costs))
        print(f'{name:28s} {answered:4d}/{len(want):<4d} {macro:6.1f} {micro:6.1f} {m(0):8.1f} {m(1):8.1f} {m(2):9.1f}')


if __name__ == '__main__':
    main()
