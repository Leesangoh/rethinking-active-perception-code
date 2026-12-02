# Simulator image

The active-exploration runs execute inside the BEHAVIOR-1K image `stanfordvl/behavior:3.9.1`
(OmniGibson 3.9.1, Isaac Sim 5.1) with the OpenAI client added (`requirements.txt`). The model
itself is served separately through an OpenAI-compatible endpoint.

## Build

From the repository root:

```bash
docker build -f docker/Dockerfile -t esi-active .
```

## Requirements

- An NVIDIA RTX GPU and the NVIDIA Container Toolkit. ESI-Bench notes that the simulator renders
  correctly only on GPUs up to the 40 series; 50-series/Blackwell GPUs give bad renders.
- The BEHAVIOR-1K assets and the OmniGibson license key, set up as described by BEHAVIOR-1K, in one
  data directory mounted at `/data` (`OMNIGIBSON_DATA_PATH=/data` in the image):
  `/data/behavior-1k-assets`, `/data/omnigibson-robot-assets`, `/data/omnigibson.key`.
- A checkout of ESI-Bench (`github.com/ESI-Bench/ESI-Bench`) for `dataset/json_clean`, mounted at
  `/workspace/ESI-Bench`. The manifests refer to questions relative to this directory.
- A model server: vLLM (or another OpenAI-compatible server) serving Qwen3.8-27B under the model
  name `qwen3.8-27b`, with `response_format` `json_schema`, `chat_template_kwargs`
  (`enable_thinking`, `reasoning_effort`), at least 28 images per prompt, a context window for 28
  images plus 40,960 output tokens, and request timeouts of at least 3,600 s on the server and on
  any proxy in between. The entropy-lookahead and Explore-EQA baselines also need `logprobs` with
  `top_logprobs=20`. The VG-AVS baseline additionally calls its own LoRA server
  (`training/vg_avs/serve.sh`).
- The unobserved_change phase reference images (`tools/render_uc_references.py`), mounted and
  named by `ESI_UC_REFERENCE_ROOT`. Without them those questions are skipped and end up unscored.

The upstream ESI-Bench README also asks to remove walls in OmniGibson's
`asset_pipeline/.../make_maps.py`. That script only regenerates traversability maps; the actor uses
the maps shipped with the assets, so the change is not needed.

## Run

```bash
docker run --rm --gpus all --network host \
  --shm-size 8g --ulimit nofile=65536:65536 \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e OPENAI_BASE_URL=http://localhost:8000/v1 -e OPENAI_API_KEY=EMPTY \
  -e ESI_UC_REFERENCE_ROOT=/outputs/uc_references \
  -v /path/to/behavior-data:/data \
  -v /path/to/ESI-Bench:/workspace/ESI-Bench:ro \
  -v "$PWD":/workspace/release:ro \
  -v /path/to/outputs:/outputs \
  -v /path/to/cache:/cache \
  esi-active \
  python /workspace/release/tools/run_manifest.py \
    --manifest /workspace/release/manifests/cohort_2420.jsonl \
    --esi-root /workspace/ESI-Bench \
    --output-dir /outputs/goals_review_xhigh \
    --condition goals_review --thinking xhigh
```

`--network host` lets the container reach a model server on the host; any network setup that
reaches `OPENAI_BASE_URL` works. `/cache` keeps Isaac Sim's shader and texture caches between
runs (`OMNIGIBSON_APPDATA_PATH=/cache/appdata` in the image).

Other configurations change only the runner options (condition table in the top-level `README.md`).

`--dry-run` prints the environment and actor arguments of every question without starting the
simulator. Environment variables read by the runner:

| Variable | Meaning |
| --- | --- |
| `OPENAI_BASE_URL`, `OPENAI_API_KEY` | model server (required; any key for an unauthenticated vLLM server) |
| `ESI_UC_REFERENCE_ROOT` | unobserved_change reference images (default `/outputs/gt_views/unobserved_change`) |
| `ESI_VGAVS_BASE_URL` | VG-AVS policy server, required by `--selector vg_avs` |
| `ESI_VGAVS_MODEL`, `ESI_VGAVS_TIMEOUT`, `ESI_VGAVS_API_KEY` | VG-AVS model name (default `vg-avs`), request timeout in seconds (default 120), optional key |

The runner sets `ESI_SELECTOR` and the entropy-lookahead settings itself and refuses to start
when any other `ESI_*` variable is set.

To render the unobserved_change references (GPU, same mounts):

```bash
docker run --rm --gpus all --shm-size 8g -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v /path/to/behavior-data:/data -v /path/to/ESI-Bench:/workspace/ESI-Bench:ro \
  -v "$PWD":/workspace/release:ro -v /path/to/outputs:/outputs -v /path/to/cache:/cache \
  esi-active bash -c 'until python /workspace/release/tools/render_uc_references.py \
    --esi-root /workspace/ESI-Bench --manifest /workspace/release/manifests/cohort_2420.jsonl \
    --out-root /outputs/uc_references; [ $? -ne 3 ]; do :; done'
```
