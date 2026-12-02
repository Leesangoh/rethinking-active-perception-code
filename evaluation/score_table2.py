#!/usr/bin/env python3
"""Table 2: per-task, micro and macro accuracy of each condition on one shared question cohort.

The cohort is every question of the configured tasks that every given condition answered, minus the excluded
material_transparency starts (data/excluded_starts.json). Per-question verdicts follow scoring.py.

usage: score_table2.py [--config CFG] [--questions MANIFEST] [--per-question OUT.tsv] NAME=RESULTS_DIR [...]
  NAME is a condition of the config (e.g. benchmark_full_thinking); other names are scored as additional columns.
"""
import argparse
import collections
import os

import yaml

import scoring

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_inputs(specs):
    inputs = {}
    for spec in specs:
        name, sep, path = spec.partition('=')
        if not (sep and name and path) or name in inputs:
            raise SystemExit(f'expected distinct NAME=RESULTS_DIR arguments, got {spec}')
        inputs[name] = path
    return inputs


def table_columns(cfg, inputs):
    """[(name, label)] in table order."""
    columns = [(name, label) for name, label in cfg['conditions'].items() if name in inputs]
    columns += [(n, n) for n in inputs if n not in cfg['conditions']]
    if not columns:
        raise SystemExit('no condition to score')
    return columns


def build_cohort(columns, verdicts, tasks, excluded, restrict):
    """question key -> task for the questions answered by every condition."""
    names = [name for name, _ in columns]
    cohort = {}
    for key in set.intersection(*(set(verdicts[n]) for n in names)):
        labels = {verdicts[n][key][1] for n in names}
        if len(labels) != 1:
            raise ValueError(f'conditions disagree on the task of {key}: {sorted(labels)}')
        task = labels.pop()
        if task in tasks and key not in excluded and (restrict is None or key in restrict):
            cohort[key] = task
    return cohort


def score_rows(columns, verdicts, cohort):
    """question key -> {column: verdict}."""
    return {key: {name: verdicts[name][key][0] for name, _ in columns} for key in cohort}


def print_table(columns, rows, cohort, tasks):
    by = collections.defaultdict(collections.Counter)
    for key, row in rows.items():
        by[cohort[key]]['n'] += 1
        for name, _ in columns:
            by[cohort[key]][name] += row[name]
    present = [t for t in tasks if by[t]['n']]
    n = sum(by[t]['n'] for t in present)
    for i, (_, label) in enumerate(columns, 1):
        print(f'[{i}] {label}')
    print(f"{'task':26s}{'n':>6s}" + ''.join(f'{f"[{i}]":>8s}' for i in range(1, len(columns) + 1)))
    for t in present:
        print(f"{t:26s}{by[t]['n']:6d}" + ''.join(f"{100 * by[t][c] / by[t]['n']:8.1f}" for c, _ in columns))
    if n:
        print(f"{'micro':26s}{n:6d}" + ''.join(f'{100 * sum(by[t][c] for t in present) / n:8.1f}' for c, _ in columns))
        print(f"{f'macro ({len(present)} tasks)':26s}{'':6s}" + ''.join(
            f"{sum(100 * by[t][c] / by[t]['n'] for t in present) / len(present):8.1f}" for c, _ in columns))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', default=os.path.join(HERE, 'config', 'table2.yaml'))
    ap.add_argument('--questions', help='optional manifest that restricts the cohort (e.g. manifests/test_758.jsonl)')
    ap.add_argument('--per-question', help='write per-question verdicts as TSV to this path')
    ap.add_argument('inputs', nargs='+', metavar='NAME=RESULTS_DIR')
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    tasks = list(cfg['tasks'])
    inputs = parse_inputs(args.inputs)
    columns = table_columns(cfg, inputs)
    verdicts = {name: scoring.load_verdicts(path) for name, path in inputs.items()}
    excluded = scoring.excluded_question_keys()
    restrict = scoring.load_manifest(args.questions) if args.questions else None
    cohort = build_cohort(columns, verdicts, tasks, excluded, restrict)
    rows = score_rows(columns, verdicts, cohort)

    for name, path in inputs.items():
        print(f'{name:40s} {path} ({len(verdicts[name])} answered)')
    print(f'cohort: {len(cohort)} questions in {len(set(cohort.values()))} tasks; {len(excluded)} excluded starts')
    print()
    print_table(columns, rows, cohort, tasks)

    if args.per_question:
        with open(args.per_question, 'w') as f:
            f.write('\t'.join(['key', 'task'] + [c for c, _ in columns]) + '\n')
            for key in sorted(rows):
                f.write('\t'.join([key, cohort[key]] + [str(rows[key][c]) for c, _ in columns]) + '\n')


if __name__ == '__main__':
    main()
