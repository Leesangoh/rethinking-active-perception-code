# Rethinking Active Perception with Passive VLMs

Code for the simulation experiments on ESI-Bench. It includes:
- the Goals/review harness;
- the benchmark setup with common controls;
- the exploration baselines;
- the Answer-only and GT-view conditions;
- the evaluation scripts.

The code builds on the public ESI-Bench release (see `NOTICE`).

## Layout

| Path | Contents |
|---|---|
| `src/active_explore/` | Actor: the benchmark's active loop, the Goals/review harness (`native_goal_*.py`, `prompts/`), common controls (`common_controls.py`), model client, task modules of the 17 evaluated tasks |
| `src/active_explore/selectors/` | Exploration baselines: uniform random, fixed camera scan, Atanasov-style planner (`entropy_lookahead.py`), VG-AVS-style selector, Explore-EQA component |
| `src/main.py` | Single-question entry point of the actor (`pipeline.main`) |
| `src/gt_qa.py`, `src/gt_author_manifest.py` | GT-view condition: one answer from the benchmark's rendered GT views |
| `tools/run_manifest.py` | Runs a question manifest through the actor on one machine |
| `tools/replay_answer_only.py` | Answer-only condition: re-answers finished episodes from their acquired views |
| `tools/render_uc_references.py` | Renders the reference images that Unobserved Change questions need |
| `evaluation/` | Scoring rules and the scripts for Tables 1 and 2 ([README](evaluation/README.md)) |
| `manifests/` | Evaluated questions and the baseline splits ([README](manifests/README.md)) |
| `training/vg_avs/` | Training pipeline of the VG-AVS-style selector ([README](training/vg_avs/README.md)) |
| `docker/` | Simulator image and run commands ([README](docker/README.md)) |

## Requirements

- **ESI-Bench questions.** A checkout of ESI-Bench (`https://github.com/ESI-Bench/ESI-Bench`, commit
  `9f6f15ed43e81654a97de9e4db2a1fedadca2bc1`) that provides
  `dataset/json_clean` (and `src/dataset_generation` and `src/render_passive_gt.py` for rendering references and GT
  views).
- **Simulator.** OmniGibson / BEHAVIOR-1K with its assets, run inside the image in `docker/`.
- **Model server.** An OpenAI-compatible server, e.g. vLLM, serving Qwen3.8-27B under the name `qwen3.8-27b`. Set
  `OPENAI_BASE_URL` and `OPENAI_API_KEY`. The server must support JSON-schema responses and the chat-template
  arguments `enable_thinking` and `reasoning_effort`. `docker/README.md` lists the remaining server settings.

## Running episodes

Each configuration below is one call of `tools/run_manifest.py` inside the simulator image (full command in
`docker/README.md`):

```bash
python tools/run_manifest.py --manifest manifests/cohort_2420.jsonl --esi-root /workspace/ESI-Bench \
  --output-dir /outputs/goals_review_xhigh --condition goals_review --thinking xhigh
```

| Condition | Options |
|---|---|
| Goals/review, Non-thinking | `--condition goals_review --thinking off` |
| Goals/review, Full-thinking | `--condition goals_review --thinking xhigh` |
| Benchmark setup, Full-thinking | `--condition benchmark --thinking xhigh` |
| Exploration baseline (Table 1, `manifests/test_758.jsonl`) | `--condition benchmark --thinking xhigh --selector {random,fixed_scan,entropy_lookahead,explore_eqa,vg_avs}` |

Additional requirements by condition:
- **Unobserved Change.** These questions read reference images from `ESI_UC_REFERENCE_ROOT`; render them once with
  `tools/render_uc_references.py`.
- **VG-AVS-style selector.** It calls its own adapter server (`training/vg_avs/serve.sh`) at `ESI_VGAVS_BASE_URL`.
- **Atanasov-style planner.** Its entropy weight (lambda) is set with `--lookahead-lambda`.
  `evaluation/select_lambda.py` selects it on `manifests/val_84.jsonl`.

## Answer-only and GT-view conditions

Answer-only re-asks the final answer of finished Non-thinking episodes with xhigh reasoning:

```bash
python tools/replay_answer_only.py collect --source /outputs/goals_review_off/results --out /outputs/goals_review_answer_only \
  --reference-root /outputs --include-rigid-option-phrase
python tools/replay_answer_only.py run --out /outputs/goals_review_answer_only
```

`--reference-root` is the directory that contains `ESI_UC_REFERENCE_ROOT` (here `/outputs/uc_references`), where the
Unobserved Change reference images are found. `--include-rigid-option-phrase` also re-asks Rigid Containment episodes
whose answer repeats the question's option phrase. `run` sends its requests to `OPENAI_BASE_URL` without an API key, so
serve the model without authentication for this step.

The GT-view condition answers from views rendered by ESI-Bench's passive GT renderer (`src/render_passive_gt.py` in
the ESI-Bench checkout); `--author-manifest-root` is its output root, which holds `manifest.jsonl`. `gt_qa.py` runs
inside the simulator image, since it imports the actor's pipeline, and Unobserved Change questions again read
`ESI_UC_REFERENCE_ROOT`. Use `--preset qwen-instruct` for GT Non-thinking and
`--preset qwen-thinking --reasoning-effort xhigh` for GT Answer-only:

```bash
ESI_UC_REFERENCE_ROOT=/outputs/uc_references \
python src/gt_qa.py --manifest manifests/cohort_2420.jsonl --dataset-root /workspace/ESI-Bench/dataset/json_clean \
  --author-manifest-root /outputs/gt_views --results-root /outputs/gt_answer_only \
  --preset qwen-thinking --reasoning-effort xhigh
```

## Evaluation

The scripts score stored answer records and need neither the simulator nor a model server:

```bash
python evaluation/score_table2.py NAME=RESULTS_DIR ...                                    # Table 2
python evaluation/table1.py --manifest manifests/test_758.jsonl NAME=RESULTS_DIR ...      # Table 1
```

`evaluation/README.md` describes the scoring rules and the inputs of each table.

## Tests

The tests are CPU-only and do not start the simulator.

| Suite | Command |
|---|---|
| Actor and selectors (inside the simulator image) | `python -m pytest -q -p no:cacheprovider src/active_explore/tests` |
| GT-view loader | `python -m pytest -q -p no:cacheprovider src/test_gt_author_manifest.py` |
| Scoring rules | `python -m unittest discover -s evaluation` |
| VG-AVS training data | `cd training/vg_avs && python -m unittest test_data` |

Two actor tests read ESI-Bench question files from `ESI_DATASET_ROOT` (default `dataset/json_clean` under the
repository root) and are skipped without them; set `ESI_DATASET_ROOT=<ESI-Bench>/dataset/json_clean` to include them.
Unset the variable before running `tools/run_manifest.py`.
