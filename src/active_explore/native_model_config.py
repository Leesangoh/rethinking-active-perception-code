"""Common generation controls and per-call model records (model time for Table 1)."""
from copy import deepcopy
import json
import os
from pathlib import Path


def common_enabled(config):
    return bool(config.enable_thinking or config.reasoning_effort or config.retry_empty_length_once
                or config.native_goal_feedback or getattr(config, "common_controls", False)
                or getattr(config, "common_controls_xhigh", False))


def settings(config):
    return {"enable_thinking": config.enable_thinking, "reasoning_effort": config.reasoning_effort,
            "retry_empty_length": config.retry_empty_length_once}


def validate(config):
    if getattr(config, "common_controls", False):
        thinking_xhigh = getattr(config, "common_controls_xhigh", False)
        expected_values = (dict(provider="gpt", model="qwen3.8-27b", temperature=.2, top_p=.9,
                                max_new_tokens=40960, max_steps=30)
                           if thinking_xhigh else
                           dict(provider="gpt", model="qwen3.8-27b", temperature=.2, top_p=.9,
                                max_new_tokens=4096, max_steps=30))
        for key, expected in expected_values.items():
            if getattr(config, key) != expected:
                raise ValueError(f"common controls require {key}={expected!r}")
        if thinking_xhigh:
            if config.enable_thinking is not True or config.reasoning_effort != "xhigh":
                raise ValueError("--common-controls-xhigh requires thinking on with reasoning_effort='xhigh'")
        elif config.enable_thinking or config.reasoning_effort is not None:
            raise ValueError("common controls without --common-controls-xhigh require thinking off and no reasoning_effort")
    elif getattr(config, "common_controls_xhigh", False):
        raise ValueError("--common-controls-xhigh requires --common-controls")
    if (config.enable_thinking or config.reasoning_effort or config.retry_empty_length_once) and config.provider != "gpt":
        raise ValueError("explicit thinking/retry controls require the GPT-compatible client")
    if bool(config.enable_thinking) != bool(config.reasoning_effort):
        raise ValueError("--enable-thinking and --reasoning-effort must be supplied together")


def normalize_usage(usage):
    usage = usage or {}
    details = usage.get("completion_tokens_details") or {}
    return {"prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens", usage.get("reasoning_tokens")),
            "total_tokens": usage.get("total_tokens")}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


class ConfiguredClient:
    """Model client wrapper that applies the common controls and keeps one record per call.

    Each call is also written to <root>/call_NNNN.json; the VG-AVS data builder
    reads the request text from these files.
    """

    def __init__(self, client, config, root):
        self.client, self.config, self.root = client, config, Path(root)
        self.records = []
        self.step, self.kind = 0, "ordinary"

    def context(self, step, kind):
        self.step, self.kind = step, kind

    def generate_json(self, **kwargs):
        kwargs.update(settings(self.config))
        call_id = len(self.records) + 1
        entry = {"call_id": call_id, "decision_round": self.step, "kind": self.kind,
                 "attempts": [], "usage": None}
        self.records.append(entry)
        def observer(record):
            if record["status"] == "started":
                entry["attempts"].append(deepcopy(record))
            else:
                entry["attempts"][-1] = deepcopy(record)
                if record.get("usage"):
                    entry["usage"] = normalize_usage(record["usage"])
            atomic_json(self.root / f"call_{call_id:04d}.json", entry)
        kwargs["attempt_observer"] = observer
        return self.client.generate_json(**kwargs)

    def summaries(self, step=None):
        return [{"call_id": r["call_id"], "decision_round": r["decision_round"], "kind": r["kind"],
                 "usage": r["usage"] or normalize_usage(None),
                 "attempts": [{"attempt": a["attempt"], "status": a["status"],
                                "usage": normalize_usage(a.get("usage")),
                                "wall_seconds": a.get("wall_seconds")} for a in r["attempts"]]}
                for r in self.records if step is None or r["decision_round"] == step]
