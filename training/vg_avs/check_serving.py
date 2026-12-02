#!/usr/bin/env python3
"""Check a served VG-AVS adapter through the selector's own request path, before a test run uses it.

Sends held-out SFT examples exactly as the evaluated selector does (selectors/vg_avs.py request_body, a strict JSON schema over
the menu) to ESI_VGAVS_BASE_URL and reports the parse rate and the exact-action accuracy against the SFT labels. The
accuracy should be close to the trainer's validation action accuracy for the same adapter; a large gap means the
served prompt, image or adapter differs from training. Image paths in --val are resolved against ESI_ROOT.
usage: ESI_VGAVS_BASE_URL=http://localhost:8001/v1 check_serving.py --val <data dir>/val_sft.jsonl
                      [--n 64] [--seed 0] [--model vg-avs]
"""
import argparse, collections, json, os, random, sys, time
from pathlib import Path

from common import ROOT, policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--val', type=Path, required=True, help='val_sft.jsonl written by build_sft.py')
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--model', default=os.environ.get('ESI_VGAVS_MODEL', 'vg-avs'))
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    selector = policy.VGAVSSelector(model=a.model)
    rows = [json.loads(line) for line in open(a.val)]
    rows = random.Random(a.seed).sample(rows, min(a.n, len(rows)))
    counts, per_task, seconds = collections.Counter(), collections.defaultdict(collections.Counter), []
    for row in rows:
        body = policy.request_body(row['question'], row['options'], row['actions'], ROOT / row['image'], a.model)
        tick = time.monotonic()
        response = selector._complete(body)
        seconds.append(time.monotonic() - tick)
        try:
            action = policy.parse_action(response['choices'][0]['message']['content'], row['actions'])
            counts['parsed'] += 1
        except ValueError:
            action = None
        hit = action == row['label']
        counts['correct'] += hit
        per_task[row['task']]['n'] += 1
        per_task[row['task']]['correct'] += hit
    n = len(rows)
    print(json.dumps({'n': n, 'parsed': counts['parsed'] / n, 'action_accuracy': counts['correct'] / n,
                      'median_seconds': sorted(seconds)[n // 2], 'model': a.model,
                      'per_task': {t: f"{c['correct']}/{c['n']}" for t, c in sorted(per_task.items())}}, indent=1))


if __name__ == '__main__':
    sys.exit(main())
