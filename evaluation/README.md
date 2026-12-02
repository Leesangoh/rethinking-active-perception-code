# Evaluation

These scripts score stored answer records with the rules below and print per-task, micro and macro accuracy and, on the
test split, mean episode costs. They need Python 3.8 or
newer and PyYAML (used only by `score_table2.py`). They do not need the simulator or a model endpoint.

| File | Purpose |
|---|---|
| `scoring.py` | Per-question scoring rules shared by every table |
| `score_table2.py` | Table 2 / Table 6: per-task, micro and macro accuracy of each condition on the shared cohort |
| `table1.py` | Table 1: accuracy, executed actions, model time and candidate previews on the test split |
| `select_lambda.py` | Lambda choice for the Atanasov-style planner on the validation split |
| `config/table2.yaml` | Tasks, condition names and labels |
| `data/excluded_starts.json` | The 72 excluded Material Transparency questions |
| `data/stacking_orders.json` | Certified stacking orders of the Stacking & Stability questions |
| `test_scoring.py` | CPU unit tests of the rules: `python -m unittest discover -s evaluation` |

## Inputs

A results directory holds the answer records of one condition: `<output-dir>/results` of `tools/run_manifest.py`,
the `--out` of `tools/replay_answer_only.py`, or the `--results-root` of `src/gt_qa.py`. It holds one `*_answer.json`
per question under `<task>/...`. Files under `trajectories/` are ignored. A question is identified by its dataset
path after `json_clean/`, taken from the record's `source_json`. The same identifier is used in every condition and in
the manifests (`../manifests`).

## Scoring rules (`scoring.py`)

Every condition is scored with the same rules:

1. **Errors.** A record with an `error` field or `skipped: true` is a harness failure, not an answer, and is
   skipped. The question is then unanswered.
2. **Stored verdict.** A record is correct when the benchmark's task scorer stored `correct: true`.
3. **Answer normalisation.** These deterministic string rules can turn an incorrect verdict into a correct one:
   - Geometric Configuration: the prompt lists the option word `random`, but the ground truth is `random triangle`.
     A bare `random` is mapped to `random triangle`.
   - Misspelled options: an answer that resembles exactly one option is mapped to that option. The match needs a
     `difflib` ratio of at least 0.72 and a lead of at least 0.08 over the next option.
   - When the task parser replaced a misspelled option by an abstention, the answer written after the reasoning block
     is used instead.
   - Long-Term Navigation: when an answer gives the whole route instead of only the blanks, the entries at the
     `[please fill in]` positions are compared with the ground truth.
4. **Abstentions and parsing failures** count as wrong.
5. **Stacking & Stability.** The benchmark scorer accepts the dataset order plus any order that the episode itself
   built and the simulator certified as stable. The accepted set therefore depends on what each episode happened to
   build. To give every condition one shared accepted set, an answer is scored against the certified orders of the
   question listed in `data/stacking_orders.json`. Records whose order
   cannot be parsed keep their stored verdict. The file must exist; scoring a stacking record without it raises an
   error.
6. **Rigid Containment.** The benchmark scorer maps answers to container display names such as `medium toy box`. When
   the model repeats the question's own option phrase, such as `medium container`, the scorer stores no verdict. Such
   an answer is mapped by its size word (small, medium, large or big) to the only container whose display name has that
   word, and then compared with the ground-truth container. If no container or more than one container has the size
   word, the answer is wrong. Any other unscored answer is also wrong.

## Table 2 (`score_table2.py`)

```
python evaluation/score_table2.py \
  benchmark_non_thinking=RESULTS/benchmark_non_thinking \
  benchmark_full_thinking=RESULTS/benchmark_full_thinking \
  goals_review_non_thinking=RESULTS/goals_review_non_thinking \
  goals_review_answer_only=RESULTS/goals_review_answer_only \
  goals_review_full_thinking=RESULTS/goals_review_full_thinking \
  gt_non_thinking=RESULTS/gt_non_thinking \
  gt_answer_only=RESULTS/gt_answer_only \
  [--per-question verdicts.tsv]
```

- **Cohort.** The cohort is every question of the 17 tasks that every given condition answered, minus the
  questions in `data/excluded_starts.json`. All columns are scored on this set.
- **Accuracy.** Micro accuracy pools all cohort questions. Macro accuracy is the unweighted mean over tasks.
- **Other uses.** Names that are not in the config are scored as extra columns. `--questions MANIFEST` restricts the
  cohort to a manifest, e.g. `--questions manifests/test_758.jsonl`.

## Table 1 (`table1.py`)

```
python evaluation/table1.py --manifest manifests/test_758.jsonl \
  random=RESULTS/random fixed_scan=RESULTS/fixed_scan atanasov=RESULTS/atanasov \
  vg_avs=RESULTS/vg_avs explore_eqa=RESULTS/explore_eqa \
  benchmark_full_thinking=RESULTS/benchmark_full_thinking
```

- **Accuracy.** Accuracy uses the rules above on the 758 test questions. An unanswered question counts as wrong. Macro
  is the mean over the 17 tasks; micro is over all 758 questions.
- **Costs.** Costs are means over the answer files of the test questions:
  - Executed actions: history entries that the environment handled and that are not a stop.
  - Model time: wall time of every attempt of every model call in the episode (per-round and final calls, retries
    included, each call counted once), plus the selector's own model time (option scoring, semantic scoring, or the
    policy call).
  - Previews: the simulator candidate renders used before acting.

## Lambda selection (`select_lambda.py`)

```
python evaluation/select_lambda.py --manifest manifests/val_84.jsonl \
  10=RESULTS/atanasov_lambda10 30=RESULTS/atanasov_lambda30 100=RESULTS/atanasov_lambda100 [--output choice.json]
```

Selection rule:
- Every run must answer at least 95% of the validation questions.
- Runs are compared on the questions that all runs answered.
- The chosen lambda has the best macro accuracy. Ties go to fewer rounds per question.
