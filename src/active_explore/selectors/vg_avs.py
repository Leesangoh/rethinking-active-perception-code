"""VG-AVS action policy. The benchmark-setup loop retains stopping and final answering.

Prompt/parse helpers are shared with offline training and need no simulator or
OpenAI SDK. Decision is imported lazily so data preparation can import this
module on its own, outside the selector package.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen


CAMERA_ACTIONS = (
    "move_forward", "move_backward", "move_left", "move_right", "move_up",
    "move_down", "turn_left", "turn_right", "turn_up", "turn_down",
)


def action_system_prompt(actions):
    """The task's native command spellings, with an action-only output contract.

    Physical rules are the action interface of the benchmark loop's task prompts.
    No answer, confidence or stop field is learned by this replacement selector.
    The finite public menu supplies the task-specific object names.
    """
    actions = list(actions)
    if not actions or len(set(actions)) != len(actions) or any(
            not isinstance(a, str) or not a.strip() or a == "stop" for a in actions):
        raise ValueError("VG-AVS needs a nonempty, unique native action menu without stop")
    prompt = (
        "You control the camera and the task's native physical actions in a 3D indoor scene.\n"
        "Choose the next action that reveals evidence needed to answer the question.\n"
        "Base camera interface: move_forward, move_backward, move_left, move_right, "
        "move_up, move_down translate by 0.25 metres; turn_left, turn_right, turn_up, "
        "turn_down rotate by 15 degrees. Translation is horizontal except move_up/down.\n"
    )
    if any(a.startswith("pick up ") for a in actions):
        prompt += "Always pick up an object before placing it. Use exactly the public object names.\n"
    if any(a.startswith("place ") for a in actions):
        prompt += ("place <object> on top of <object> tests stacking stability. "
                   "place <object> on the floor resets the object to its original position.\n")
    if any(a.startswith("put ") and " inside " in a for a in actions):
        prompt += "put <object> inside <container> tests whether the object fits inside.\n"
    if "put_on_slope" in actions:
        prompt += "put_on_slope places the object on the slope to test whether it slides.\n"
    if "pickup" in actions:
        prompt += "pickup lifts the container to reveal whether the small object moves with it.\n"
    if "pour" in actions:
        prompt += "pour moves the small object upward and out past the container rim to test containment.\n"
    return (prompt + "Available native actions:\n" + json.dumps(actions, ensure_ascii=False)
            + '\nReturn exactly one JSON object: {"action":"<one available native action>"}.\n'
            + "Choose only the action; the Base model handles stopping and answering.")


def policy_messages(question, options, actions):
    """TRL conversational format; images are supplied in a separate column."""
    # Rigid-containment HF questions can mention several containees or order
    # containers differently. The benchmark loop tests the single object named
    # in its native menu. Derive that public question identically during fitting and serving.
    pickups = [a[len("pick up "):] for a in actions if a.startswith("pick up ")]
    if len(pickups) == 1:
        prefix = "put " + pickups[0] + " inside "
        containers = [a[len(prefix):] for a in actions if a.startswith(prefix)]
        if containers:
            question = "Which container does the {} best fit inside?".format(pickups[0])
            options = containers
    return [
        {"role": "system", "content": action_system_prompt(actions)},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Question: " + question + "\nOptions: " + json.dumps(options, ensure_ascii=False)},
        ]},
    ]


def parse_action(text, actions):
    """Reject prose, stop, extra fields, duplicate keys and out-of-menu actions."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    if not isinstance(text, str):
        raise ValueError("Policy completion must be text")
    parsed = json.loads(text, object_pairs_hook=unique)
    if not isinstance(parsed, dict) or set(parsed) != {"action"}:
        raise ValueError("Expected only the action field")
    action = parsed["action"]
    if not isinstance(action, str) or action == "stop" or action not in actions:
        raise ValueError("Policy action is outside the current native menu")
    return action


def request_body(question, options, actions, image_path, model):
    path = Path(image_path)
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    data_url = "data:{};base64,{}".format(mime, base64.b64encode(path.read_bytes()).decode("ascii"))
    messages = policy_messages(question, options, actions)
    messages[1]["content"][0] = {"type": "image_url", "image_url": {"url": data_url}}
    return {
        "model": model, "messages": messages, "temperature": 0.0,
        "max_tokens": 128, "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "vg_avs_action", "strict": True, "schema": {
                "type": "object", "properties": {"action": {"type": "string", "enum": list(actions)}},
                "required": ["action"], "additionalProperties": False,
            },
        }},
    }


class VGAVSSelector:
    name = "vg_avs"
    replaces_stop = False

    def __init__(self, base_url=None, model=None, timeout=None, transport=None):
        self.base_url = base_url or os.environ.get("ESI_VGAVS_BASE_URL", "")
        self.model = model or os.environ.get("ESI_VGAVS_MODEL", "vg-avs")
        self.timeout = float(timeout or os.environ.get("ESI_VGAVS_TIMEOUT", "120"))
        self.transport = transport

    def reset(self, episode):
        # The policy uses only the question, public choices, menu and current
        # image passed at select time; never retain privileged episode metadata.
        pass

    def _complete(self, body):
        if self.transport is not None:
            return self.transport(body)
        if not self.base_url:
            raise ValueError("Set ESI_VGAVS_BASE_URL to the LoRA server's /v1 URL")
        headers = {"Content-Type": "application/json"}
        key = os.environ.get("ESI_VGAVS_API_KEY")
        if key:
            headers["Authorization"] = "Bearer " + key
        request = Request(self.base_url.rstrip("/") + "/chat/completions",
                          data=json.dumps(body).encode(), headers=headers, method="POST")
        with urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def select(self, ctx):
        from .base import Decision

        started = time.monotonic()
        body = request_body(ctx.question, ctx.options, ctx.actions, ctx.image_path, self.model)
        response = self._complete(body)
        choice = response["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError("VG-AVS completion did not finish normally")
        action = parse_action(choice["message"]["content"], ctx.actions)
        return Decision(
            action=action,
            cost={"candidate_renders": 0, "scoring_calls": 1, "seconds": time.monotonic() - started},
            notes={"policy_model": self.model, "usage": response.get("usage", {})},
        )
