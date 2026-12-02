#!/usr/bin/env python3
"""Answer-only replay: re-ask the final answer of finished Non-thinking episodes with xhigh thinking.

Starting from the LAST request of each finished episode (the episode's
http_wire/request_NNNN.json, in which images are referenced by the sha256 of their data URL), which
already carries the action history with the model's per-step reasoning, the question reference
images, the recent views and the current view, the block of "[Past view from step k]" images is
replaced by ALL past views (steps 1..N-1, chronological, from the stored step PNGs) and the model is
asked once more for a final answer, with the response schema restricted to its stop (final answer)
alternative. The request is sent with thinking enabled at xhigh effort and a 16,384-token budget;
temperature and top_p are those of the stored request. No new actions are taken.

Image cap: 28 per request. When references + past views + current view exceed it, past views are
subsampled at a uniform stride that always keeps the most recent past view. Physical-action finals
(the last request carries post-action frames and no "[CURRENT VIEW - step N]" label) keep their
frames, and every stored step view is prepended.

Subcommands:
  collect   build one request per finished episode under <out>/_jobs/ (images inline)
  run       send the requests and write one answer record per episode under <out>/

--source is a Non-thinking results directory holding <task>/<scene>/<room>/<question>_answer.json.
Each episode's step views (step_NNN.png) are in the record's step_image_dir, and its request
files (http_wire/request_NNNN.json) in the first ancestor of that directory holding http_wire/
(the layout written by tools/run_manifest.py).

Example:
  python tools/replay_answer_only.py collect --source results/goals_review_off/results \\
      --out results/goals_review_answer_only --reference-root gt_views --include-rigid-option-phrase
  python tools/replay_answer_only.py run --out results/goals_review_answer_only --base-url http://localhost:8000/v1
"""
import argparse
import ast
import base64
import collections
import copy
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ACTOR = Path(__file__).resolve().parents[1] / 'src' / 'active_explore'
REPLAY = {'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': 'xhigh'},
          'reasoning_effort': 'xhigh', 'max_completion_tokens': 16384}
MAX_IMAGES = 28
PAST = re.compile(r'^\[Past view from step (\d+)\]$')
CURRENT = re.compile(r'^\[CURRENT VIEW - step (\d+)\]$')

_utils = None


# ---------------------------------------------------------------- scoring
def norm(s):
    return re.sub(r'[\s_\-]+', ' ', str(s).strip().lower())


def utils():
    global _utils
    if _utils is None:
        sys.path.insert(0, str(ACTOR))
        import utils as u  # the actor's own normalizers (json/pathlib only)
        _utils = u
    return _utils


def _stacking_norm(s):
    return re.sub(r'[\s\-]+', '_', str(s).strip().lower())


def parsed_order(d):
    """Stacking order (three object names) from a parsed answer, else None."""
    fp = d.get('final_parsed')
    if isinstance(fp, list) and len(fp) == 3:
        return [_stacking_norm(x) for x in fp]
    m = re.findall(r'\d\)\s*([^0-9]+?)(?=\s*\d\)|$)', str(d.get('answer') or ''))
    return [_stacking_norm(x) for x in m][:3] if len(m) >= 3 else None


def score_answer(rec, answer):
    """Verdict for `answer` under the scorer rule of rec's task, from the fields the
    source run's scorer stored. Returns True/False, or None when unscorable."""
    t = rec.get('task') or ''
    if answer in (None, ''):
        return None
    a = str(answer)
    gt = rec.get('ground_truth')
    if t == 'rigid_containment':
        names = {norm(c['display']): c['name'] for c in rec.get('container_choices') or []}
        pred = names.get(norm(a))
        if pred is None:
            for disp, name in names.items():
                if disp in norm(a) or norm(a) in disp:
                    pred = name
                    break
        return (pred == rec.get('gt_cont_name')) if pred and rec.get('gt_cont_name') else None
    if t == 'view_hallucination':
        return norm(a) == norm(rec.get('target_category'))
    if t == 'spatial_distance':
        return norm(a) == norm(gt)
    if t == 'stacking_stability':
        order = parsed_order({'answer': a})
        accepted = [[norm(x).replace(' ', '_') for x in o] for o in (gt or [])]
        return (order in accepted) if order else False
    if t == 'material_transparency':
        return utils().compute_exact_match(a, rec.get('correct_answer'), rec.get('options'))
    # generic exact match (label tasks and the specular_reflection family)
    return utils().compute_exact_match(a, gt, rec.get('options'))


# ---------------------------------------------------------------- request rebuild
def episode_dirs(rec):
    """(directory holding http_wire/, directory holding step_NNN.png) of one answer record."""
    step_dir = Path(rec.get('step_image_dir') or '')
    if not rec.get('step_image_dir') or not step_dir.is_dir():
        return None, None
    for anc in [step_dir] + list(step_dir.parents):
        if (anc / 'http_wire').is_dir():
            return anc, step_dir
    return None, None


def png_index(ep, rec, reference_roots):
    """data-URL sha256 -> (path, base64) for every candidate image the policy could have
    received: the episode's own frames plus the question's reference renders under
    <reference_root>/<task>/<scene>__<room>__<id>/ (unobserved_change sends its
    [QUESTION REFERENCE IMAGE n] parts from there)."""
    idx = {}
    files = list(ep.rglob('*.png'))
    if rec.get('scene') and rec.get('room'):
        for root in reference_roots:
            files += list(Path(root).glob(f"*/{rec['scene']}__{rec['room']}__*/**/*.png"))
    for f in files:
        raw = f.read_bytes()
        b64 = base64.b64encode(raw)
        idx[hashlib.sha256(b'data:image/png;base64,' + b64).hexdigest()] = (f, b64)
    return idx


def b64_of(path):
    return base64.b64encode(path.read_bytes())


def build_job(ep, step_dir, rec, reference_roots):
    reqs = sorted(ep.glob('**/http_wire/request_*.json'))
    if not reqs:
        return {'status': 'no_wire'}
    j = json.load(open(reqs[-1]))
    body = copy.deepcopy(j['body'])
    idx = png_index(ep, rec, reference_roots)
    missing = 0
    rebuilt = False    # whether a message's image block was rebuilt
    for m in body['messages']:
        if not isinstance(m.get('content'), list):
            continue
        parts = m['content']
        # locate the current-view label and the existing past-view block
        cur_i = next((i for i, p in enumerate(parts) if p.get('type') == 'text' and CURRENT.match(p['text'].strip())), None)
        if cur_i is None:
            continue
        n_step = int(CURRENT.match(parts[cur_i]['text'].strip()).group(1))
        keep = []
        skip_next_image = False
        for p in parts:
            if p.get('type') == 'text' and PAST.match(p['text'].strip()):
                skip_next_image = True
                continue
            if p.get('type') == 'image_url' and skip_next_image:
                skip_next_image = False
                continue
            keep.append(p)
        # resolve the remaining images (reference images + current view) by sha
        n_fixed = 0
        for p in keep:
            if p.get('type') != 'image_url':
                continue
            iu = p['image_url']
            iu = ast.literal_eval(iu) if isinstance(iu, str) else iu
            hit = idx.get(iu.get('sha256'))
            if hit is None:
                missing += 1
                continue
            p['image_url'] = {'url': 'data:image/png;base64,' + hit[1].decode('ascii')}
            n_fixed += 1
        past_steps = list(range(1, n_step))
        budget = MAX_IMAGES - n_fixed
        capped = len(past_steps) > budget
        if capped and budget > 0:
            # uniform stride over the past, always keeping the most recent past step
            stride_idx = [round(i * (len(past_steps) - 1) / (budget - 1)) for i in range(budget)] if budget > 1 else [len(past_steps) - 1]
            past_steps = [past_steps[i] for i in sorted(set(stride_idx))]
        elif budget <= 0:
            past_steps = []
        block = []
        for s in past_steps:
            f = step_dir / f'step_{s:03d}.png'
            if not f.is_file():
                missing += 1
                continue
            b64 = b64_of(f)
            block.append({'type': 'text', 'text': f'[Past view from step {s}]'})
            block.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b64.decode('ascii')}})
        cur_j = next(i for i, p in enumerate(keep) if p.get('type') == 'text' and CURRENT.match(p['text'].strip()))
        m['content'] = keep[:cur_j] + block + keep[cur_j:]
        rebuilt = True
    if not rebuilt:
        # Physical-action finals (e.g. inclined_plane): the last request carries the history text and the
        # post-action frames but no "[CURRENT VIEW - step N]" label. Keep it as is (frames resolved by sha)
        # and prepend every stored step view so the model also sees the exploration photos.
        for m in body['messages']:
            if not isinstance(m.get('content'), list):
                continue
            parts = m['content']
            n_fixed = 0
            for p in parts:
                if p.get('type') != 'image_url':
                    continue
                iu = p['image_url']
                iu = ast.literal_eval(iu) if isinstance(iu, str) else iu
                hit = idx.get(iu.get('sha256'))
                if hit is None:
                    missing += 1
                    continue
                p['image_url'] = {'url': 'data:image/png;base64,' + hit[1].decode('ascii')}
                n_fixed += 1
            steps = sorted(step_dir.glob('step_*.png'))
            budget = MAX_IMAGES - n_fixed
            capped = len(steps) > budget
            if capped and budget > 0:
                stride_idx = [round(i * (len(steps) - 1) / (budget - 1)) for i in range(budget)] if budget > 1 else [len(steps) - 1]
                steps = [steps[i] for i in sorted(set(stride_idx))]
            elif budget <= 0:
                steps = []
            block = []
            for f in steps:
                b64 = b64_of(f)
                block.append({'type': 'text', 'text': f'[Past view from step {int(f.stem.split("_")[1])}]'})
                block.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b64.decode('ascii')}})
            first_img = next((i for i, p in enumerate(parts) if p.get('type') == 'image_url'), len(parts))
            m['content'] = parts[:first_img] + block + parts[first_img:]
            rebuilt = True
            break
    if not rebuilt:
        return {'status': 'no_current_view_label'}
    if missing:
        return {'status': 'missing_images', 'missing': missing}
    rf = body.get('response_format') or {}
    schema = ((rf.get('json_schema') or {}).get('schema') or {})
    if 'anyOf' in schema:
        stop = [b for b in schema['anyOf'] if (b.get('properties', {}).get('action') or {}).get('enum') == ['stop']]
        if stop:
            schema['anyOf'] = stop
    body['chat_template_kwargs'] = REPLAY['chat_template_kwargs']
    body.pop('reasoning_effort', None)
    body['reasoning_effort'] = REPLAY['reasoning_effort']
    body['max_completion_tokens'] = REPLAY['max_completion_tokens']
    return {'status': 'ok', 'body': body}


def collect(args):
    source, out_root = args.source, args.out
    jobs_root = out_root / '_jobs'
    jobs_root.mkdir(parents=True, exist_ok=True)
    stat = collections.Counter()
    files = sorted(f for f in source.rglob('*_answer.json') if f.relative_to(source).parts[0] != 'trajectories')
    if args.limit:
        files = files[:args.limit]
    selected = None
    if args.manifest:
        selected = set()
        for line in args.manifest.read_text().splitlines():
            if line.strip():
                item = json.loads(line)
                selected.add(str(item['metadata']).replace('\\', '/').split('json_clean/')[-1])
    for f in files:
        try:
            rec = json.load(open(f))
        except Exception:
            stat['unreadable'] += 1
            continue
        if selected is not None and str(rec.get('source_json') or '').replace('\\', '/').split('json_clean/')[-1] not in selected:
            stat['outside_selection'] += 1
            continue
        if rec.get('correct') is None:
            # rigid_containment: the benchmark's scorer returns None when the answer is the question's own
            # option phrase ('medium container'); those episodes are valid and are replayed on request.
            option_phrase = rec.get('task') == 'rigid_containment' and re.search(r'\b(small|medium|large|big)\b', str(rec.get('answer') or '').lower())
            if not (args.include_rigid_option_phrase and option_phrase):
                stat['skipped'] += 1
                continue
        rel = f.relative_to(source)
        job_path = jobs_root / rel.with_suffix('.job.json')
        if (out_root / rel).exists() or job_path.exists():
            stat['exists'] += 1
            continue
        ep, step_dir = episode_dirs(rec)
        job = build_job(ep, step_dir, rec, args.reference_root) if ep is not None else {'status': 'no_episode_dir'}
        stat[job['status']] += 1
        if job['status'] != 'ok':
            continue
        job['result_relpath'] = str(rel)
        # Question fields of the answer record that the scoring rules read.
        job['record'] = {k: rec.get(k) for k in ('source_json', 'task', 'scene', 'room', 'question_id', 'options', 'ground_truth',
                         'container_choices', 'gt_cont_name', 'gt_display',
                         'target_category', 'correct_answer')}
        job_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = job_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(job))
        os.replace(tmp, job_path)
    print(f"[collect] {dict(stat)}")


# ---------------------------------------------------------------- requests
def post(endpoint, body, timeout=900):
    for attempt in range(1, 4):
        try:
            r = requests.post(endpoint, json=body, timeout=(15, timeout))
        except requests.RequestException as e:
            err = str(e)
            time.sleep(20 * attempt)
            continue
        if r.status_code >= 500:
            err = f'http {r.status_code}'
            time.sleep(20 * attempt)
            continue
        if r.status_code != 200:
            return None, f'http {r.status_code}: {r.text[:200]}'
        return r.json(), None
    return None, err


def parse_content(content):
    """First JSON object after the thinking block."""
    if not isinstance(content, str):
        return {}
    content = content.split('</think>')[-1]
    dec = json.JSONDecoder()
    for i, ch in enumerate(content):
        if ch != '{':
            continue
        try:
            d, _ = dec.raw_decode(content[i:])
        except ValueError:
            continue
        if isinstance(d, dict):
            return d
    return {}


def run_one(job_path, out_root, endpoint):
    job = json.load(open(job_path))
    rec = job['record']
    resp, err = post(endpoint, job['body'], timeout=1500)
    out = dict(rec)
    if resp is None:
        out.update(final_answer=None, predicted_answer=None, correct=None)
        out['replay'] = {'status': 'transport_error', 'error': err}
    else:
        msg = resp['choices'][0]['message']
        parsed = parse_content(msg.get('content'))
        answer = parsed.get('answer')
        out['final_answer'] = {'answer': answer, 'reasoning': parsed.get('reasoning'), 'confidence': parsed.get('confidence'), 'action': parsed.get('action')}
        out['predicted_answer'] = answer
        try:
            out['correct'] = score_answer(rec, answer)
        except Exception:
            out['correct'] = None
        out['replay'] = {'status': 'ok' if answer not in (None, '') else 'no_answer',
                         'finish_reason': resp['choices'][0].get('finish_reason'), 'raw_content': msg.get('content') or ''}
    dest = out_root / job['result_relpath']
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(out, ensure_ascii=False))
    os.replace(tmp, dest)
    return out['replay']['status'], out['correct']


def run(args):
    if not args.base_url:
        raise SystemExit('set --base-url or OPENAI_BASE_URL')
    endpoint = args.base_url.rstrip('/') + '/chat/completions'
    out_root = args.out
    jobs = sorted((out_root / '_jobs').rglob('*.job.json'))
    pending = [j for j in jobs if not (out_root / str(j.relative_to(out_root / '_jobs')).replace('.job.json', '.json')).exists()]
    if args.limit:
        pending = pending[:args.limit]
    print(f"[run] jobs={len(jobs)} pending={len(pending)} workers={args.workers}", flush=True)
    stat = collections.Counter()
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, j, out_root, endpoint): j for j in pending}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                status, correct = fut.result()
                stat[status] += 1
                stat['correct'] += 1 if correct else 0
            except Exception as e:
                stat['exception'] += 1
                print(f"   exception on {futs[fut].name}: {e}", flush=True)
            if i % 25 == 0 or i == len(pending):
                print(f"   {i}/{len(pending)} {dict(stat)} {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect', help='build the replay requests')
    c.add_argument('--source', type=Path, required=True, help='Non-thinking results directory (answer records)')
    c.add_argument('--out', type=Path, required=True, help='output directory of the replay')
    c.add_argument('--reference-root', type=Path, action='append', default=[],
                   help='parent of a reference-image root such as ESI_UC_REFERENCE_ROOT; images are matched as <dir>/*/<scene>__<room>__<id>/**/*.png; repeatable')
    c.add_argument('--manifest', type=Path, help='optional question manifest (jsonl with "metadata") restricting the episodes')
    c.add_argument('--include-rigid-option-phrase', action='store_true',
                   help='also replay rigid_containment episodes answered with the option phrase (unscored by the benchmark scorer)')
    c.add_argument('--limit', type=int)
    r = sub.add_parser('run', help='send the requests and write the answer records')
    r.add_argument('--out', type=Path, required=True, help='output directory of the replay (holds _jobs/)')
    r.add_argument('--base-url', default=os.environ.get('OPENAI_BASE_URL'),
                   help='OpenAI-compatible endpoint, e.g. http://localhost:8000/v1 (default: $OPENAI_BASE_URL)')
    r.add_argument('--workers', type=int, default=3)
    r.add_argument('--limit', type=int)
    a = p.parse_args()
    {'collect': collect, 'run': run}[a.cmd](a)


if __name__ == '__main__':
    main()
