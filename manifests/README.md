# Question manifests

Each manifest is a JSON Lines file with one question per line:

```
{"task": "connectivity", "metadata": "dataset/json_clean/Cognitive Mapping/Connectivity/Beechwood_0_garden/full_scene/q_001.json"}
```

- `metadata` is the question file's path relative to the root of an ESI-Bench checkout (the directory that contains
  `dataset/json_clean`). `tools/run_manifest.py` joins it to its `--esi-root` argument.
- `task` is the actor's task name. It matches the task directory of the results and the task names in
  `evaluation/config/table2.yaml`. The actor resolves the task module from the question file itself and uses this
  name only as a fallback.
- The evaluation scripts identify a question by the part of `metadata` after `json_clean/`.

| File | Questions | Use |
|---|---:|---|
| `cohort_2420.jsonl` | 2,420 | The evaluated questions of Tables 2 and 6 (17 tasks) |
| `test_758.jsonl` | 758 | Test split of Table 1 (14 scenes) |
| `train_1662.jsonl` | 1,662 | Training pool of the VG-AVS-style selector (37 scenes; contains `val_85`) |
| `val_85.jsonl` | 85 | Validation split: 5 questions per task from the training pool (selector checkpoint selection) |
| `val_84.jsonl` | 84 | `val_85` without one question; used for the lambda selection of the Atanasov-style planner |

## Cohort

`cohort_2420.jsonl` lists the questions of the 17 evaluated tasks that every Qwen condition of Tables 2 and 6
answered, minus the 72 Material Transparency questions with invalid initial scenes
(`evaluation/data/excluded_starts.json`).

## Baseline splits

The splits are scene-disjoint subsets of the cohort. `build_split.py` rebuilds all four from `cohort_2420.jsonl`
alone, and `python manifests/build_split.py --check` confirms that they are identical to the shipped files.

- **Test.** Questions from scenes whose name starts with `Pomaria`, `office_cubicles`, `Wainscott` or `school_` form
  the test split.
- **Training pool.** All other questions form the training pool.
- **Validation.** For each task, the validation split takes the 5 training-pool questions with the smallest
  `sha256("42\n" + question key)`.
- **val_84.** This is `val_85` without one Rigid Containment question (`hall_conference_large/conference_hall_0`).
