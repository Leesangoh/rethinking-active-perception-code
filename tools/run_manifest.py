#!/usr/bin/env python3
"""Run a question manifest through the active-exploration actor on one machine.

Each manifest line is {"task": <task name>, "metadata": <question JSON>}. A relative metadata
path is resolved against --esi-root (the ESI-Bench checkout holding dataset/json_clean);
absolute paths are used as given.

Every question is one call of ``pipeline.parse_args(argv)`` and ``pipeline.run_one(config,
env_cache)`` with ``config.keep_alive = True``, so consecutive questions of a scene reuse the
loaded simulator scene. Questions run in a worker subprocess. An episode failure (exception,
skipped episode, crash or watchdog timeout) ends that worker; the question is retried in a
fresh process and counted as unscored after --max-attempts attempts. Questions whose answer
file already exists are returned unchanged by run_one, so an interrupted run can be resumed
with the same command.

Configurations:
  --condition goals_review --thinking off|xhigh       observation-goal / outcome-review harness
  --condition benchmark --thinking xhigh              the ESI-Bench active loop with common controls
  --condition benchmark --thinking xhigh --selector S  an exploration baseline inside that loop

Output under --output-dir:
  results/<task>/<scene>/<room>/<id>_answer.json   answer records
  steps/<key>/attempt-<n>/                         frames, model_calls/ per-call records, http_wire/ request bodies
  logs/worker-<n>.log                              simulator output of each worker process
  episodes.jsonl                                   start / done / failed / unscored events
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

ACTOR_DIR = Path(__file__).resolve().parents[1] / 'src' / 'active_explore'
CONDITION_FLAGS = {'goals_review': ['--native-goal-feedback'], 'benchmark': []}
THINKING = ('off', 'xhigh')
SELECTORS = ('random', 'fixed_scan', 'entropy_lookahead', 'explore_eqa', 'vg_avs')

# ESI_* variables set by this runner from its options; inherited values are replaced.
RUNNER_ENV = ('ESI_SELECTOR', 'ESI_LOOKAHEAD_LAMBDA', 'ESI_LOOKAHEAD_PHYSICAL_COST')
# ESI_* variables taken from the caller's environment. Any other ESI_* variable is refused.
PASSTHROUGH_ENV = ('ESI_UC_REFERENCE_ROOT', 'ESI_VGAVS_BASE_URL', 'ESI_VGAVS_MODEL',
                   'ESI_VGAVS_TIMEOUT', 'ESI_VGAVS_API_KEY')
FIXED_ENV = {'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '2',
             'MKL_NUM_THREADS': '2', 'TORCHINDUCTOR_COMPILE_THREADS': '2'}

# Scenes whose questions each run in their own process.
SINGLETON_SCENES = ('hall_conference_large', 'office_large')

# Watchdog, checked while an episode runs; frames are the PNGs under the attempt directory.
ABSOLUTE_EPISODE_SECONDS = 6 * 3600
FIRST_FRAME_SECONDS = 135 * 60
NO_FRAME_SECONDS = 60 * 60
PHYSICAL_NO_FRAME_SECONDS = 150 * 60
PHYSICAL_TASKS = ('inclined_plane', 'material_transparency', 'rigid_containment')
# A worker starts no new scene after this long; the next worker continues.
PROCESS_RECYCLE_SECONDS = 6 * 3600
POLL_SECONDS = 30


def episode_flags(condition, thinking):
    flags = [*CONDITION_FLAGS[condition], '--common-controls', '--retry-empty-length-once']
    if thinking == 'xhigh':
        flags += ['--common-controls-xhigh', '--enable-thinking', '--reasoning-effort', 'xhigh',
                  '--max-new-tokens', '40960']
    elif thinking != 'off':
        raise ValueError('unrecognized thinking setting: ' + str(thinking))
    return flags


def episode_argv(task, metadata, flags, results_root, step_root):
    # The second --max-new-tokens in flags (xhigh) overrides the first.
    return ['--task', task, '--metadata', str(metadata), '--provider', 'gpt', '--model', 'qwen3.8-27b',
            '--max-steps', '30', '--min-steps', '3', '--threshold', '.8', '--max-new-tokens', '4096',
            '--temperature', '.2', '--top-p', '.9', *flags, '--robot', 'R1',
            '--results-root', str(results_root), '--step-image-root', str(step_root)]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=str(path.parent))
    with os.fdopen(fd, 'w') as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write('\n')
    os.chmod(temporary, 0o644)
    os.replace(temporary, path)


def public_body(body):
    """Request body with each image data URL replaced by its sha256, by which the
    Answer-only replay finds the image among the episode's PNG files."""
    body = deepcopy(body)
    for message in body.get('messages', []):
        if isinstance(message.get('content'), list):
            for part in message['content']:
                if part.get('type') == 'image_url':
                    part['image_url'] = {'sha256': hashlib.sha256(part['image_url']['url'].encode()).hexdigest()}
    return body


@contextmanager
def record_requests(pipeline, directory):
    """Save every serialized chat-completions request of this episode as request_NNNN.json.

    The hook runs on the SDK's final HTTP request and never modifies it; headers are not
    stored. The answer-only replay reads the last of these files.
    """
    original = pipeline.build_model_client
    attached = []
    sequence = 0

    def factory(*args, **kwargs):
        model = original(*args, **kwargs)
        hooks = model.client._client.event_hooks['request']

        def record(request):
            nonlocal sequence
            if not request.url.path.endswith('/chat/completions'):
                return
            sequence += 1
            write_json(Path(directory) / f'request_{sequence:04d}.json',
                       {'body': public_body(json.loads(request.content))})

        hooks.append(record)
        attached.append((hooks, record))
        return model

    pipeline.build_model_client = factory
    try:
        yield
    finally:
        pipeline.build_model_client = original
        for hooks, record in attached:
            hooks.remove(record)


def next_attempt_dir(case_dir):
    number = 1
    while (case_dir / f'attempt-{number}').exists():
        number += 1
    return case_dir / f'attempt-{number}'


def log_event(path, event, key, **fields):
    with open(path, 'a') as stream:
        stream.write(json.dumps({'event': event, 'key': key, 'time': time.time(), **fields}) + '\n')


def read_events(path, launch):
    if not path.exists():
        return []
    # Only complete lines: the worker may be appending the last one.
    events = [json.loads(line) for line in path.read_text().split('\n')[:-1] if line.strip()]
    return [item for item in events if item.get('launch') == launch]


def worker(job_path):
    """Run the job's questions in order in this process; exit 3 on the first failure."""
    job = json.loads(Path(job_path).read_text())
    sys.path.insert(0, str(ACTOR_DIR))
    import pipeline

    flags = episode_flags(job['condition'], job['thinking'])
    events = Path(job['events'])
    env_cache = {}
    started = time.time()
    locality = None
    for row in job['rows']:
        here = (row['scene'], row['room'])
        if locality not in (None, here) and time.time() - started >= PROCESS_RECYCLE_SECONDS:
            break
        locality = here
        step_root = next_attempt_dir(Path(job['steps_root']) / row['key'])
        log_event(events, 'start', row['key'], launch=job['launch'], task=row['task'], step_root=str(step_root))
        try:
            config = pipeline.parse_args(episode_argv(row['task'], row['metadata'], flags,
                                                      job['results_root'], step_root))
            config.keep_alive = True
            with record_requests(pipeline, step_root / 'http_wire'):
                result = pipeline.run_one(config, env_cache=env_cache)
            if result.get('skipped'):
                raise RuntimeError('episode skipped: ' + str(result.get('skip_reason')))
        except Exception as exc:
            traceback.print_exc()
            log_event(events, 'failed', row['key'], launch=job['launch'], error=f'{type(exc).__name__}: {exc}')
            sys.stdout.flush()
            sys.stderr.flush()
            # os._exit keeps the exit code; og.shutdown() would end the process with code 0.
            os._exit(3)
        log_event(events, 'done', row['key'], launch=job['launch'], correct=result.get('correct'))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def timeout_reason(start, now):
    if now - start['time'] > ABSOLUTE_EPISODE_SECONDS:
        return f'episode exceeded {ABSOLUTE_EPISODE_SECONDS // 60} min'
    root = Path(start['step_root'])
    last = max((p.stat().st_mtime for p in root.rglob('*.png')), default=None) if root.exists() else None
    if last is None:
        late = now - start['time'] > FIRST_FRAME_SECONDS
        return f'no first frame after {FIRST_FRAME_SECONDS // 60} min' if late else None
    limit = PHYSICAL_NO_FRAME_SECONDS if start['task'] in PHYSICAL_TASKS else NO_FRAME_SECONDS
    return f'no new frame for {limit // 60} min' if now - last > limit else None


def run_worker(args, env, rows, launch, names):
    """Run one worker process; return (keys answered, key of the failed question or None, exit code)."""
    import signal
    import subprocess

    out = args.output_dir
    events = out / 'episodes.jsonl'
    job = out / 'logs' / f'worker-{launch:04d}.json'
    write_json(job, {'launch': launch, 'condition': args.condition, 'thinking': args.thinking, 'rows': rows,
                     'events': str(events), 'results_root': str(out / 'results'), 'steps_root': str(out / 'steps')})
    with open(out / 'logs' / f'worker-{launch:04d}.log', 'ab') as log:
        process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(job)],
                                   env=env, cwd=args.esi_root or None, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        seen = 0
        try:
            while True:
                try:
                    code = process.wait(timeout=POLL_SECONDS)
                except subprocess.TimeoutExpired:
                    code = None
                current = read_events(events, launch)
                for item in current[seen:]:
                    if item['event'] in ('done', 'failed'):
                        print(f"[{item['event']}] {names[item['key']]}"
                              + (f" :: {item['error']}" if 'error' in item else ''), flush=True)
                seen = len(current)
                if code is not None:
                    break
                running = current[-1] if current and current[-1]['event'] == 'start' else None
                reason = running and timeout_reason(running, time.time())
                if reason:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    log_event(events, 'failed', running['key'], launch=launch, error='watchdog: ' + reason)
                    print(f"[failed] {names[running['key']]} :: watchdog: {reason}", flush=True)
                    code = -signal.SIGKILL
                    break
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            raise
    current = read_events(events, launch)
    done = {item['key'] for item in current if item['event'] == 'done'}
    failed = None
    if code != 0 and current and current[-1]['event'] != 'done':
        failed = current[-1]['key']
        if current[-1]['event'] == 'start':
            log_event(events, 'failed', failed, launch=launch, error=f'worker exited with code {code}')
            print(f'[failed] {names[failed]} :: worker exited with code {code}', flush=True)
    return done, failed, code


def load_rows(args):
    rows, keys, missing = [], set(), []
    for number, line in enumerate(args.manifest.read_text().splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if set(item) != {'task', 'metadata'} or not all(isinstance(v, str) and v for v in item.values()):
            raise SystemExit(f'{args.manifest}:{number}: expected {{"task": ..., "metadata": ...}}')
        metadata = Path(item['metadata'])
        if not metadata.is_absolute():
            if args.esi_root is None:
                raise SystemExit('relative metadata paths need --esi-root')
            metadata = args.esi_root / metadata
        if not metadata.is_file():
            missing.append(str(metadata))
        # Short stable directory name of the question's step files.
        key = hashlib.sha256(f"{item['task']}\n{item['metadata']}".encode()).hexdigest()[:16]
        if key in keys:
            raise SystemExit(f'{args.manifest}:{number}: duplicate question')
        keys.add(key)
        rows.append({'key': key, 'task': item['task'], 'metadata': str(metadata),
                     'scene': metadata.parent.parent.name, 'room': metadata.parent.name})
    if missing:
        raise SystemExit(f'{len(missing)} metadata files not found, e.g. {missing[0]}')
    # Group questions of a scene and room so the worker can reuse the loaded scene.
    return sorted(rows, key=lambda row: (row['scene'], row['room'], row['metadata']))


def positive(value):
    """argparse type: a positive finite number, kept as the given string."""
    try:
        ok = math.isfinite(float(value)) and float(value) > 0
    except ValueError:
        ok = False
    if not ok:
        raise argparse.ArgumentTypeError('expected a positive finite number')
    return value


def worker_env(args, environ):
    unknown = sorted(k for k in environ if k.startswith('ESI_') and k not in RUNNER_ENV + PASSTHROUGH_ENV)
    if unknown:
        raise SystemExit('unset these variables first; they are not part of the run configurations: ' + ', '.join(unknown))
    for key in ('OPENAI_BASE_URL', 'OPENAI_API_KEY'):
        if not environ.get(key):
            raise SystemExit(f'{key} must be set (the model server, e.g. OPENAI_BASE_URL=http://localhost:8000/v1)')
    env = {k: v for k, v in environ.items() if k not in RUNNER_ENV}
    env.update(FIXED_ENV)
    if args.selector:
        env['ESI_SELECTOR'] = args.selector
    if args.selector == 'entropy_lookahead':
        env['ESI_LOOKAHEAD_LAMBDA'] = args.lookahead_lambda
        env['ESI_LOOKAHEAD_PHYSICAL_COST'] = args.lookahead_physical_cost
    if args.selector == 'vg_avs' and not env.get('ESI_VGAVS_BASE_URL'):
        raise SystemExit('the vg_avs selector needs ESI_VGAVS_BASE_URL (the server of the VG-AVS policy adapter)')
    return env


def shown_env(env):
    shown = {k: v for k, v in env.items() if k in FIXED_ENV or k.startswith(('ESI_', 'OPENAI_'))}
    return {k: '***' if k.endswith('_KEY') else v for k, v in sorted(shown.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', type=Path, help='JSONL of {"task", "metadata"} rows (required)')
    parser.add_argument('--output-dir', type=Path, help='run directory: results/, steps/, logs/ (required)')
    parser.add_argument('--esi-root', type=Path, help='ESI-Bench checkout; resolves relative metadata paths')
    parser.add_argument('--condition', choices=sorted(CONDITION_FLAGS), help='(required)')
    parser.add_argument('--thinking', choices=THINKING, help='(required)')
    parser.add_argument('--selector', choices=SELECTORS, help='exploration baseline (benchmark condition, xhigh)')
    parser.add_argument('--lookahead-lambda', type=positive, default='100',
                        help='entropy_lookahead weight of the posterior entropy (default 100)')
    parser.add_argument('--lookahead-physical-cost', type=positive, default='1',
                        help='entropy_lookahead cost of a physical action (default 1)')
    parser.add_argument('--max-attempts', type=int, default=2, help='fresh-process attempts per question (default 2)')
    parser.add_argument('--dry-run', action='store_true', help='print the environment and argv of every question')
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    for name in ('manifest', 'output_dir', 'condition', 'thinking'):
        if getattr(args, name) is None:
            parser.error('--' + name.replace('_', '-') + ' is required')
    if args.selector and (args.condition, args.thinking) != ('benchmark', 'xhigh'):
        parser.error('selectors run in the benchmark condition with --thinking xhigh')
    if args.max_attempts < 1:
        parser.error('--max-attempts must be at least 1')
    args.esi_root = args.esi_root.resolve() if args.esi_root else None
    args.output_dir = args.output_dir.resolve()
    rows = load_rows(args)
    env = worker_env(args, os.environ)
    flags = episode_flags(args.condition, args.thinking)

    if args.dry_run:
        for row in rows:
            step_root = next_attempt_dir(args.output_dir / 'steps' / row['key'])
            print(json.dumps({'key': row['key'], 'task': row['task'], 'metadata': row['metadata'],
                              'env': shown_env(env),
                              'argv': episode_argv(row['task'], row['metadata'], flags,
                                                   args.output_dir / 'results', step_root)}))
        return 0

    logs = args.output_dir / 'logs'
    logs.mkdir(parents=True, exist_ok=True)

    names = {row['key']: row['metadata'] for row in rows}
    # Worker numbers continue across invocations, so events of earlier runs are never mixed in.
    pending, attempts, unscored, launch = list(rows), {}, [], len(list(logs.glob('worker-*.json')))
    print(f'{len(rows)} questions -> {args.output_dir}', flush=True)
    while pending:
        single = pending[0]['scene'] in SINGLETON_SCENES
        batch = pending[:1] if single else [row for row in pending if row['scene'] not in SINGLETON_SCENES]
        launch += 1
        done, failed, code = run_worker(args, env, batch, launch, names)
        pending = [row for row in pending if row['key'] not in done]
        if failed is not None:
            attempts[failed] = attempts.get(failed, 0) + 1
            if attempts[failed] >= args.max_attempts:
                log_event(args.output_dir / 'episodes.jsonl', 'unscored', failed, launch=launch)
                unscored.append(names[failed])
                pending = [row for row in pending if row['key'] != failed]
        elif code != 0 and not done:
            log = logs / f'worker-{launch:04d}.log'
            raise SystemExit(f'worker exited with code {code} before any episode; see {log}')
    print(f'{len(rows) - len(unscored)} of {len(rows)} questions answered, {len(unscored)} unscored', flush=True)
    for name in unscored:
        print('unscored: ' + name)
    return 1 if unscored else 0


if __name__ == '__main__':
    sys.exit(main())
