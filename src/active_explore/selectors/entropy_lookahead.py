"""Atanasov one-step adaptation: entropy action score and Bayes-risk stop."""
import math
import os
from pathlib import Path
import time

from .base import Decision, Selector


CAMERA_ACTIONS = frozenset((
    "move_forward", "move_backward", "move_left", "move_right", "move_up", "move_down",
    "turn_left", "turn_right", "turn_up", "turn_down",
))


def distribution(values, size):
    if len(values) != size or not values or any(not math.isfinite(p) or p < 0 for p in values):
        raise ValueError("reader returned an invalid option distribution")
    total = sum(values)
    if total <= 0:
        raise ValueError("reader returned zero probability mass")
    return [p / total for p in values]


def observation_images(ctx, outcome=None):
    """The ordinary reference/recent-five/current window, capped at 28 images."""
    references = [path for path in ctx.reference_image_paths if path.exists()]
    pending = []
    for item in ctx.history[-5:]:
        past = ctx.image_path.parent / item["image"]
        if past.exists():
            pending.append(past)
        pending.extend(Path(path) for path in item.get("extra_image_paths", []) if Path(path).exists())
    # A candidate is the next measurement, appended to the current observations.
    current = [ctx.image_path] + ([outcome] if outcome is not None else [])
    room = max(0, 28 - len(references) - len(current))
    return references[:28 - len(current)] + (pending[-room:] if room else []) + current


class EntropyLookaheadSelector(Selector):
    name = "entropy_lookahead"
    replaces_stop = True

    def reset(self, episode):
        # Lambda must be chosen on training scenes, never silently guessed here.
        value = os.environ.get("ESI_LOOKAHEAD_LAMBDA")
        if value is None:
            raise ValueError("entropy_lookahead requires ESI_LOOKAHEAD_LAMBDA")
        self.lam = float(value)
        self.physical_cost = float(os.environ.get("ESI_LOOKAHEAD_PHYSICAL_COST", "1"))
        if not math.isfinite(self.lam) or self.lam <= 0:
            raise ValueError("ESI_LOOKAHEAD_LAMBDA must be positive and finite")
        if not math.isfinite(self.physical_cost) or self.physical_cost <= 0:
            raise ValueError("ESI_LOOKAHEAD_PHYSICAL_COST must be positive and finite")

    def select(self, ctx):
        started = time.monotonic()
        cost = {"candidate_renders": 0, "scoring_calls": 0, "seconds": 0.0,
                "render_seconds": 0.0, "scoring_seconds": 0.0}

        def score(images):
            tick = time.monotonic()
            cost["scoring_calls"] += 1
            result = distribution(ctx.reader.option_distribution(images, ctx.question, ctx.options), len(ctx.options))
            cost["scoring_seconds"] += time.monotonic() - tick
            return result

        if ctx.step >= min(ctx.max_steps, 30):
            cost["seconds"] = time.monotonic() - started
            return Decision(None, stop=True, cost=cost, notes={"reason": "max_steps"})
        belief = score(observation_images(ctx))
        candidates = []
        for index, action in enumerate(ctx.actions):
            path = ctx.work_dir / "previews" / f"round_{ctx.step:03d}" / f"candidate_{index:03d}" / "outcome.png"
            preview = ctx.sim.preview(action, path)
            cost["candidate_renders"] += 1
            cost["render_seconds"] += preview.seconds
            candidate = {"action": action, "ok": preview.ok, "image": str(preview.image_path),
                         "seconds": preview.seconds}
            candidates.append(candidate)
            if not preview.ok:
                continue
            posterior = score(observation_images(ctx, preview.image_path))
            g = 1.0 if action in CAMERA_ACTIONS else self.physical_cost
            entropy = -sum(p * math.log(p) for p in posterior if p > 0)
            candidate.update(probabilities=posterior, movement_cost=g, entropy=entropy,
                             score=g + self.lam * entropy,
                             continuation_risk=g + self.lam * (1 - max(posterior)))
        valid = [item for item in candidates if item["ok"]]
        if not valid:
            raise RuntimeError("entropy_lookahead could not render any candidate")
        best = min(valid, key=lambda item: item["score"])
        stop_risk = self.lam * (1 - max(belief))
        continuation = min(item["continuation_risk"] for item in valid)
        stop = stop_risk <= continuation
        cost["seconds"] = time.monotonic() - started
        return Decision(None if stop else best["action"], stop=stop, cost=cost,
                        notes={"belief": belief, "lambda": self.lam, "physical_cost": self.physical_cost,
                               "stop_risk": stop_risk, "continuation_risk": continuation,
                               "best_action": best["action"], "candidates": candidates,
                               "reason": "bayes_stop" if stop else "entropy_minimum"})
