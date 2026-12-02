"""Offline one-step GRPO reward. No rendering or reader calls at train time."""
from __future__ import annotations

from common import policy


def completion_text(completion):
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and len(completion) == 1 and completion[0].get("role") == "assistant":
        content = completion[0].get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list) and all(p.get("type") == "text" for p in content):
            return "".join(p["text"] for p in content)
    return ""


class RewardTable:
    def __init__(self, outcomes, states):
        self.actions = {s["state_id"]: s["actions"] for s in states}
        self.correctness = {}
        for row in outcomes:
            state_id = row["state_id"]
            if state_id not in self.actions:
                continue
            if row["action"] not in self.actions[state_id]:
                raise ValueError("Score for an action outside the public menu")
            value = row.get("correctness", 0)
            if value not in (0, 1):
                raise ValueError("Correctness reward must be binary")
            key = (state_id, row["action"])
            if row.get("scored") and row.get("ok"):
                if key in self.correctness and self.correctness[key] != value:
                    raise ValueError("Conflicting scores for one state/action")
                self.correctness[key] = int(value)

    def components(self, completion, state_id):
        if state_id not in self.actions:
            raise ValueError("Unknown reward state: " + state_id)
        try:
            action = policy.parse_action(completion_text(completion), self.actions[state_id])
        except (ValueError, TypeError):
            return 0.0, 0.0
        return 1.0, float(self.correctness.get((state_id, action), 0))

    def reward(self, completions, state_id, **kwargs):
        if len(completions) != len(state_id):
            raise ValueError("Reward completions/state ids have different lengths")
        return [0.3 * form + correct for form, correct in
                (self.components(c, s) for c, s in zip(completions, state_id))]
