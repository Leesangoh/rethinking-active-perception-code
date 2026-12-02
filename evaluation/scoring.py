"""Per-question scoring rules shared by every table.

A question is identified by its dataset path relative to ``json_clean/``, which is the same in every condition. Each
stored ``*_answer.json`` record is turned into a 0/1 verdict:

* records that carry an ``error`` field are harness failures, not answers, and are skipped;
* stacking_stability is scored against the certified stacking orders in data/stacking_orders.json, so every condition
  shares one accepted-answer set (the file must exist);
* rigid_containment answers that repeat the question's own option phrase ("medium container") are mapped by their size
  word to the unique container carrying that word (rigid_correct);
* all other records use the benchmark's stored ``correct`` verdict plus the deterministic answer normalisations in
  normalized_correct; abstentions and unparseable answers count as wrong.

A question without a scorable record is unanswered; the table scripts count it as wrong or leave it out of the cohort.
"""
import difflib
import glob
import json
import os
import re

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
STACKING_ORDERS = os.path.join(DATA_DIR, 'stacking_orders.json')
EXCLUDED_STARTS = os.path.join(DATA_DIR, 'excluded_starts.json')

# Records and manifests spell the stacking task in two ways; tables group it under one name.
TASK_ALIASES = {'stacking_&_stability': 'stacking_stability'}


def canonical_task(task):
    return TASK_ALIASES.get(task, task)


def question_key(record, path=''):
    """Dataset path of the question relative to json_clean/."""
    src = record.get('source_json') or record.get('metadata') or path
    return str(src).split('json_clean/')[-1]


def record_task(record):
    return canonical_task(record.get('task') or record.get('small_task') or '?')


# ---------------------------------------------------------------- stacking_stability: certified orders
_stacking_orders = None


def stacking_orders():
    """question key -> list of certified bottom-to-top orders. Raises when the data file is missing."""
    global _stacking_orders
    if _stacking_orders is None:
        with open(STACKING_ORDERS) as f:
            _stacking_orders = json.load(f)
    return _stacking_orders


def _object_name(s):
    return re.sub(r'[\s\-]+', '_', str(s).strip().lower())


def is_stacking(record):
    return 'stacking' in _object_name(record.get('task') or record.get('small_task') or '')


def parsed_order(record):
    """The three-object order the model answered, or None when it cannot be read."""
    fp = record.get('final_parsed')
    if isinstance(fp, list) and len(fp) == 3:
        return [_object_name(x) for x in fp]
    m = re.findall(r'\d\)\s*([^0-9]+?)(?=\s*\d\)|$)', str(record.get('answer') or ''))
    return [_object_name(x) for x in m][:3] if len(m) >= 3 else None


def pooled_correct(record, key):
    """Stacking answers are correct when they match any certified order of the question; other records (and stacking
    answers that cannot be parsed or have no certified orders) keep their stored verdict."""
    if not is_stacking(record):
        return record.get('correct')
    orders = stacking_orders().get(key)
    order = parsed_order(record)
    if not orders or order is None:
        return record.get('correct')
    return order in orders


# ---------------------------------------------------------------- answer normalisation
# Deterministic string rules, applied identically to every condition:
#   geometric_configuration  the prompt lists the option word "random" while the ground truth is "random triangle";
#                            a bare "random" answer is mapped to "random triangle";
#   long_term_navigation     when an answer gives the full route (one entry per step) instead of the blanks only, the
#                            entries at the "[please fill in]" positions are compared with the ground truth;
#   misspelled options       an answer that unambiguously resembles exactly one option is mapped to it.
FUZZY_CUTOFF, FUZZY_MARGIN = 0.72, 0.08
TASK_OPTIONS = {'geometric_configuration': ['equilateral', 'isosceles', 'random triangle']}
_STEP = re.compile(r'\d+\. Choose the next region to explore\.\s*(.*?)(?=\s*\d+\. Choose|\s*You have reached|$)', re.S)
_ABSTAIN = ('not sure', 'unsure', 'none', '')
_JSON_ANS = re.compile(r'\{[^{}]*"answer"\s*:\s*"([^"]*)"')


def _n(s):
    return re.sub(r'\s+', ' ', str(s).strip().lower().replace('_', ' '))


def fuzzy_option(ans, options):
    """The unique option a misspelled answer resembles (difflib ratio >= 0.72, ahead of the runner-up by >= 0.08),
    else None. Exact matches return None because they are already scored by the stored verdict."""
    a = _n(ans)
    opts = [_n(o) for o in options if o]
    if not a or not opts or a in opts:
        return None
    scores = sorted(((difflib.SequenceMatcher(None, a, o).ratio(), o) for o in opts), reverse=True)
    if scores[0][0] >= FUZZY_CUTOFF and (len(scores) == 1 or scores[0][0] - scores[1][0] >= FUZZY_MARGIN):
        return scores[0][1]
    return None


def _emitted(record):
    """The answer string written after the reasoning block, used when the task parser replaced a misspelled option
    by an abstention."""
    raw = record.get('raw_text') or record.get('raw_output') or ''
    m = _JSON_ANS.search(str(raw).split('</think>')[-1])
    return m.group(1).strip() if m else None


def _answer(record):
    fa = record.get('final_answer')
    a = fa.get('answer') if isinstance(fa, dict) else None
    if a in (None, ''):
        a = record.get('predicted_answer') if record.get('predicted_answer') not in (None, '') else record.get('answer')
    if str(a).strip().lower() in _ABSTAIN:
        e = _emitted(record)
        if e and str(e).strip().lower() not in _ABSTAIN:
            return e
    return a


def normalized_correct(record, key):
    """0/1 verdict of a non-rigid record: the stored (or stacking-pooled) verdict, else the normalisation rules."""
    if pooled_correct(record, key) in (True, 1):
        return 1
    task = record.get('task') or record.get('small_task') or ''
    ans, gt = _answer(record), record.get('ground_truth')
    if ans in (None, '') or gt in (None, ''):
        return 0
    if task == 'geometric_configuration':
        a = _n(ans)
        a = 'random triangle' if a == 'random' else a
        if a == _n(gt):
            return 1
        return 1 if fuzzy_option(a, TASK_OPTIONS['geometric_configuration']) == _n(gt) else 0
    if task == 'long_term_navigation':
        gts = [_n(x) for x in str(gt).split('|')]
        a = [_n(x) for x in str(ans).split('|')]
        if a == gts:
            return 1
        steps = [p.strip() for p in _STEP.findall(record.get('question') or '')]
        blanks = [i for i, p in enumerate(steps) if 'please fill in' in p.lower()]
        return 1 if blanks and len(a) == len(steps) and [a[i] for i in blanks] == gts else 0
    opts = record.get('options')
    if isinstance(opts, list) and opts and all(isinstance(o, str) for o in opts) and isinstance(gt, str):
        f = fuzzy_option(ans, opts)
        return 1 if f is not None and f == _n(gt) else 0
    return 0


# ---------------------------------------------------------------- rigid_containment: size-word rule
_SIZE = re.compile(r'\b(small|medium|large|big)\b')


def rigid_correct(record):
    """The benchmark scorer maps answers to container display names ("medium toy box") and stores correct=None when
    the answer is the question's own option phrase ("medium container"). Such an answer is mapped by its size word to
    the unique container whose display name carries that word and compared with the ground-truth container. Anything
    else that is unscored (abstention, no answer, ambiguous size word) is wrong."""
    if record.get('correct') in (True, 1):
        return 1
    if record.get('correct') is not None:
        return 0
    m = _SIZE.search(str(record.get('predicted_answer') or record.get('answer') or '').lower())
    gt = _SIZE.search((record.get('gt_display') or '').lower())
    if not m or not gt:
        return 0
    sizes = []
    for choice in record.get('container_choices') or []:
        s = _SIZE.search(choice.get('display', '').lower())
        sizes.append(s.group(1) if s else None)
    if sizes.count(m.group(1)) != 1:
        return 0
    return 1 if m.group(1) == gt.group(1) else 0


# ---------------------------------------------------------------- results directories
def answer_records(results_dir):
    """(path, record) for every readable *_answer.json under results_dir, outside per-episode trajectory stores."""
    if not os.path.isdir(results_dir):
        raise FileNotFoundError('results directory not found: ' + results_dir)
    for path in sorted(glob.glob(os.path.join(results_dir, '**', '*_answer.json'), recursive=True)):
        if '/trajectories/' in '/' + os.path.relpath(path, results_dir).replace(os.sep, '/'):
            continue
        try:
            with open(path) as f:
                record = json.load(f)
        except Exception:
            continue
        yield path, record


def load_verdicts(results_dir):
    """question key -> (verdict 0/1, task) for every answered question of a results directory."""
    out = {}
    for path, record in answer_records(results_dir):
        if record.get('error') or record.get('skipped'):
            continue
        key = question_key(record, path)
        task = record_task(record)
        out[key] = (rigid_correct(record) if task == 'rigid_containment' else normalized_correct(record, key), task)
    return out


def load_manifest(path):
    """question key -> task of a manifest ({"task": ..., "metadata": ".../json_clean/<key>"} per line)."""
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[row['metadata'].split('json_clean/')[-1]] = canonical_task(row['task'])
    return out


def excluded_question_keys(path=EXCLUDED_STARTS):
    """Questions removed from every condition. Raises when the data file is missing."""
    with open(path) as f:
        return {row['key'] for row in json.load(f)['questions']}
