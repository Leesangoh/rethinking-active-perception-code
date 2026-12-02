# Rethinking Active Perception with Passive VLMs

[Project page](https://leesangoh.github.io/rethinking-active-perception/)

Code for the simulation experiments on ESI-Bench: the Goals/review harness, the original benchmark prompt, the
exploration baselines, the Answer-only and GT-view conditions, and the evaluation scripts. It builds on
[ESI-Bench](https://github.com/ESI-Bench/ESI-Bench) (see `NOTICE`).

| Path | Contents |
|---|---|
| `src/active_explore/` | Agent loop, prompts, task modules; exploration baselines in `selectors/` |
| `tools/` | Manifest runner, Answer-only replay, Unobserved Change reference rendering |
| `src/gt_qa.py` | GT-view condition |
| `evaluation/` | Scoring and the scripts for Tables 1 and 2 |
| `manifests/` | Evaluated questions and baseline splits |
| `training/vg_avs/` | VG-AVS-style selector training and serving |
| `docker/` | Simulator image and run command |

## Setup

- ESI-Bench at commit `9f6f15ed43e81654a97de9e4db2a1fedadca2bc1`.
- OmniGibson / BEHAVIOR-1K simulator image from `docker/`.
- An OpenAI-compatible server (e.g. vLLM) serving Qwen3.8-27B as `qwen3.8-27b`; set `OPENAI_BASE_URL` and
  `OPENAI_API_KEY`.

## Run

Inside the simulator image:

```bash
python tools/run_manifest.py --manifest manifests/cohort_2420.jsonl --esi-root /workspace/ESI-Bench \
  --output-dir /outputs/goals_review_xhigh --condition goals_review --thinking xhigh
```

| Condition | Options |
|---|---|
| Goals/review, Non-thinking / Full-thinking | `--condition goals_review --thinking {off,xhigh}` |
| Original prompt, Full-thinking | `--condition benchmark --thinking xhigh` |
| Exploration baselines (`manifests/test_758.jsonl`) | `--condition benchmark --thinking xhigh --selector {random,fixed_scan,entropy_lookahead,explore_eqa,vg_avs}` |

- Unobserved Change questions read reference images from `ESI_UC_REFERENCE_ROOT` (render with
  `tools/render_uc_references.py`).
- The VG-AVS-style selector calls `training/vg_avs/serve.sh` at `ESI_VGAVS_BASE_URL`.

Answer-only (the model server must accept requests without an API key):

```bash
python tools/replay_answer_only.py collect --source /outputs/goals_review_off/results \
  --out /outputs/answer_only --reference-root /outputs --include-rigid-option-phrase
python tools/replay_answer_only.py run --out /outputs/answer_only
```

GT views, rendered with ESI-Bench's `src/render_passive_gt.py` (`--preset qwen-instruct` for Non-thinking):

```bash
ESI_UC_REFERENCE_ROOT=/outputs/uc_references \
python src/gt_qa.py --manifest manifests/cohort_2420.jsonl --dataset-root /workspace/ESI-Bench/dataset/json_clean \
  --author-manifest-root /outputs/gt_views --results-root /outputs/gt_answer_only \
  --preset qwen-thinking --reasoning-effort xhigh
```

## Evaluate

```bash
python evaluation/score_table2.py NAME=RESULTS_DIR ...                                 # Table 2
python evaluation/table1.py --manifest manifests/test_758.jsonl NAME=RESULTS_DIR ...   # Table 1
```
