# VG-AVS-style selector: training pipeline

This directory trains the VG-AVS-style exploration baseline of Table 1. A LoRA adapter on the
language model of Qwen3.8-27B learns to choose one native benchmark command per round from the
current image, the question, its answer options and the round's action menu. Training has two
stages: supervised fine-tuning (SFT) on pose-derived labels, then offline one-step GRPO with a
frozen-reader reward. At test time vLLM serves the adapter as model `vg-avs`. The selector in
`src/active_explore/selectors/vg_avs.py` queries it once per round. The benchmark loop keeps
stopping and final answering.

The policy prompt, output parser and request body are imported from that selector file, and the
frozen reader is `src/active_explore/selectors/reader.py`. Training and serving therefore send the
same model-facing text.

## Files

| File | Purpose |
| --- | --- |
| `common.py` | Shared IO, deterministic ids, split guards (`question_key`, `is_test_scene`), the imported policy module |
| `poses.py` | Native camera arithmetic (0.25 m, 15 degrees) and the nearest-GT-viewpoint label rule |
| `build_sft.py` | Query states and SFT labels from stored training-scene episodes (CPU) |
| `render_candidates.py` | `plan`: one job per camera command per state; `render`: candidate outcome images (simulator) |
| `runtime.py` | Simulator replay factory for `render`, and the frozen reader factory for scoring |
| `score_candidates.py` | Scores every rendered outcome with the frozen reasoning-off reader |
| `pack_images.py` | JPEG training pack (at most 524,288 px) |
| `rewards.py` | GRPO reward: 0.3 for a valid in-menu action plus 1.0 for frozen-reader correctness |
| `training_common.py` | Shared arguments, datasets, language-only LoRA, trainer settings |
| `train_sft.py`, `train_grpo.py` | The two training stages (TRL) |
| `serve.sh`, `check_serving.py` | vLLM LoRA server and a held-out check through the selector's request path |
| `setup_env.sh`, `requirements.txt`, `requirements-serve.txt` | Training and serving environments |
| `test_data.py` | CPU unit tests (no simulator, GPU or model endpoint) |

## Environments

* **CPU tools** (`build_sft.py`, `render_candidates.py plan`, `pack_images.py`, tests): Python 3.8 or
  newer with numpy, scipy and Pillow.
* **Rendering** (`render_candidates.py render`): the benchmark's simulator container with the
  BEHAVIOR assets and one GPU per render process, as for benchmark episodes.
* **Scoring** (`score_candidates.py`): the actor's Python requirements (`openai`, `httpx`, `numpy`).
  It also needs an OpenAI-compatible endpoint serving the frozen Qwen3.8-27B that returns
  `top_logprobs` (20) and accepts `chat_template_kwargs.enable_thinking`.
* **Training**: `ESI_VGAVS_VENV=<new venv> ESI_VGAVS_MODEL_PATH=<Qwen3.8-27B> bash training/vg_avs/setup_env.sh train`
  (Python 3.11, CUDA 12.8 torch, transformers 5.15.1, TRL 1.15.0, PEFT, flash-linear-attention,
  causal-conv1d).
* **Serving**: `ESI_VGAVS_VENV=<new venv> ESI_VGAVS_MODEL_PATH=<Qwen3.8-27B> bash training/vg_avs/setup_env.sh serve`
  (vLLM 0.31.0, kept separate so its torch pin cannot change the training environment).

Environment variables read by these scripts:

| Variable | Meaning |
| --- | --- |
| `ESI_ROOT` | Base of relative paths stored in the data files (images, episodes, answers). Default: release root |
| `ESI_VGAVS_ACTOR_ROOT` | Directory holding the release's `src/active_explore` and ESI-Bench's `dataset/json_clean`. Default: release root, which does not contain the dataset (see Pipeline) |
| `ESI_VGAVS_MODEL_PATH` | Local Qwen3.8-27B weights (trainers' `--model` default, `serve.sh`, `setup_env.sh`) |
| `OPENAI_BASE_URL`, `OPENAI_API_KEY` | Frozen reader endpoint for scoring, e.g. `http://localhost:8000/v1` (`ESI_READER_API_KEY` overrides the key) |
| `ESI_VGAVS_BASE_URL`, `ESI_VGAVS_MODEL` | Served adapter for `check_serving.py` and the selector, e.g. `http://localhost:8001/v1`, `vg-avs` |

## Pipeline

The commands run from the release root. `W` is any working directory, and the angle brackets name
inputs described in each step.

```bash
export ESI_ROOT=$PWD
W=work/vg_avs
ln -s /path/to/ESI-Bench/dataset dataset
```

### 1. Split

Table 1 evaluates 758 questions from 14 held-out scenes, those whose names start with `Pomaria`,
`office_cubicles`, `Wainscott` or `school_`. The other 37 scenes form the training pool of 1,662
questions. Its validation subset holds 85 questions: per task, the 5 questions with the smallest
`sha256("42\n" + question_key)`. The remaining 1,577 questions are used for fitting. The splits are
the manifests `manifests/train_1662.jsonl` (validation questions included), `manifests/val_85.jsonl`
and `manifests/test_758.jsonl`. `build_sft.py` refuses manifests that contain a test scene. The
rendering, scoring and training tools reject any state from a test scene
(`common.validate_states`), and the trainers reject any question shared by the training and
validation files.

### 2. Query states and labels

```bash
python training/vg_avs/build_sft.py \
    --train manifests/train_1662.jsonl --val manifests/val_85.jsonl \
    --runs <benchmark runs> <goals_review runs> \
    --output-dir $W/data
```

Inputs:

* `--runs`: one or more run directories of the direct-VLM loop on the training-pool questions.
  Every episode of every run contributes states, in the order of `--runs`. The Table 1 selector uses
  two runs, in this order: `tools/run_manifest.py --condition benchmark --thinking xhigh` and
  `--condition goals_review --thinking off`. Episodes are found from the answer records under each
  directory: a record's `step_image_dir` is its episode directory, which holds the `step_NNN.png` frames
  and `model_calls/call_NNNN.json`. The task's public action menu
  is read from the episode's stored model requests.
* ESI-Bench's `dataset/json_clean` question files under `ESI_VGAVS_ACTOR_ROOT` (the `dataset` link above,
  or set the variable to a directory that has both `src/active_explore` and `dataset/json_clean`).
  Target poses are the question's `gt_camera_poses` (`camera_poses` when absent).

Each stored step yields one query state: the camera before that step's action, the step image,
and the prefix of dispatched actions before it. The label is the camera command whose result is
closest to the nearest GT viewpoint, with distance = position distance (m) + 0.25 |yaw difference| +
0.25 |pitch difference| (rad). A state yields an SFT example only if that command reduces the
distance (`--include-non-improving` labels the rest too). Every state is kept for rendering. A
physical command executed in an episode whose final answer is correct under the scoring rules of
`evaluation/scoring.py` is used as the label instead. Outputs are `train_states`, `val_states`,
`train_sft`, `val_sft` (JSONL) and `build_report.json`.

### 3. Candidate jobs

```bash
for S in train val; do
  python training/vg_avs/render_candidates.py plan --split $S \
      --states $W/data/${S}_states.jsonl --jobs $W/data/${S}_jobs.jsonl
done
```

`plan` creates one job per camera command in each state's menu (10 per state).

### 4. Candidate rendering (simulator)

Rendering runs inside the simulator container, with `ESI_VGAVS_ACTOR_ROOT` naming a directory that holds the
release's `src/active_explore` and ESI-Bench's `dataset/json_clean`. Inside the container, `ESI_ROOT` must name the
same directory that `ESI_ROOT` named when `build_sft.py` ran, because the states store answer files and frames
relative to it:

```bash
python training/vg_avs/render_candidates.py render --split train \
    --states $W/data/train_states.jsonl --jobs $W/data/train_jobs.jsonl \
    --shard 0 --shards 2 [--max-questions Q] \
    --output-dir $W/render/train/0 --outcomes $W/render/train/0/outcomes.jsonl
```

For each state, `runtime.ReplayFactory` rebuilds the task from its question file. It replays the
episode's action prefix, since episodes store no physics snapshots, restores the query camera,
and renders every camera candidate with `SimHandle.preview`. It checks that the camera returns to
the query pose after each preview. States of one question are visited in trajectory order, so each
replay extends the previous one. `--max-questions` bounds the budget to whole questions in a fixed
hash order. Rendering resumes from `--outcomes`. Run one process per shard and GPU.

### 5. Frozen-reader scoring

```bash
export OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=<key>
python training/vg_avs/score_candidates.py --split train \
    --states $W/data/train_states.jsonl --outcomes $W/render/train/*/outcomes.jsonl \
    --output $W/scores/train_scores.jsonl
```

Repeat with `--split val`. The reader is the frozen Qwen3.8-27B with reasoning off. It receives the
outcome image, the question and the lettered options, and returns one token with the top-20
log-probabilities. The option distribution comes from those letters, and an outcome is correct when
its argmax option is a correct answer. Scoring resumes from `--output`.

### 6. Packing

```bash
python training/vg_avs/pack_images.py --data $W/data --out $W/pack
```

Images are converted to JPEG (quality 90), downscaled to at most 524,288 pixels, the trainer's cap.
The pack directory is the trainers' `--data-root`.

### 7. SFT

```bash
export CUDA_VISIBLE_DEVICES=0,1,2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
P=$W/pack
torchrun --standalone --nproc_per_node=3 training/vg_avs/train_sft.py \
    --model $ESI_VGAVS_MODEL_PATH --train $P/data/train_sft.jsonl --val $P/data/val_sft.jsonl \
    --data-root $P --output-dir $W/train/sft
```

The defaults are the training settings (see Settings). The best epoch by `eval_action_accuracy` is saved
as `best_adapter`.

### 8. GRPO

```bash
torchrun --standalone --nproc_per_node=3 training/vg_avs/train_grpo.py \
    --model $ESI_VGAVS_MODEL_PATH --train $P/data/train_states.jsonl --val $P/data/val_states.jsonl \
    --data-root $P --sft-adapter $W/train/sft/best_adapter \
    --scores $W/scores/train_scores.jsonl $W/scores/val_scores.jsonl --output-dir $W/train/grpo
```

Training starts from the SFT adapter. The KL reference is a frozen copy of the SFT adapter. Only
states with at least one scored outcome are used. Physical and unscored actions earn no correctness reward. The
checkpoint with the best `eval_reward` is saved as `best_adapter`.

### 9. Serving and check

```bash
CUDA_VISIBLE_DEVICES=0 ESI_VGAVS_SERVE_VENV=<serve venv> ESI_VGAVS_MODEL_PATH=<Qwen3.8-27B> \
ESI_VGAVS_ADAPTER=$W/train/grpo/best_adapter ESI_VGAVS_PORT=8001 bash training/vg_avs/serve.sh

ESI_VGAVS_BASE_URL=http://localhost:8001/v1 \
python training/vg_avs/check_serving.py --val $W/data/val_sft.jsonl
```

`check_serving.py` sends held-out SFT examples through the selector's own request body, using the
unpacked PNG frames as the selector does at test time. It reports the parse rate and the
exact-action accuracy against the labels. The Table 1 row runs
`tools/run_manifest.py --condition benchmark --thinking xhigh --selector vg_avs` on the test manifest with
`ESI_VGAVS_BASE_URL` set to this server.

## Settings

The trainers' defaults are the training settings.

* Both stages: LoRA rank 32, alpha 64, dropout 0 on the language model's q/k/v/o/gate/up/down
  projections (vision encoder frozen), per-device batch 1, gradient accumulation 16, 3 GPUs, cosine
  schedule, warmup ratio 0.03, fused AdamW, bf16, gradient checkpointing, seed 42, images at most
  524,288 px, reasoning off.
* SFT: learning rate 2e-5, 2 epochs, completion-only loss, best epoch by `eval_action_accuracy`.
* GRPO: learning rate 1e-6, beta 0.04, G = 16 completions per state, 1 epoch, temperature 1.0,
  top-p 1.0, at most 128 completion tokens, group-scaled rewards, KL reference = frozen SFT adapter,
  best checkpoint by `eval_reward`.

Serving: vLLM 0.31.0, bf16, tensor parallel 1, `--max-model-len 8192`, `--max-num-seqs 16`, one
image per prompt, `max_pixels` 524,288, LoRA rank 32. `ESI_VGAVS_GPU_MEMORY` sets
`--gpu-memory-utilization`. Selector requests: temperature 0, at most 128 tokens, reasoning off, and a strict JSON
schema whose `action` enum is the round's menu.
Requests time out after 120 s (`ESI_VGAVS_TIMEOUT`) and are not retried.

## Tests

```bash
cd training/vg_avs && python -m unittest test_data
```

The tests check label geometry against the actor's camera arithmetic, query-state alignment,
answer domains, split guards, the preview contract, reward lookup, the GRPO group size and LoRA
targeting. They need no simulator, GPU or model endpoint.
