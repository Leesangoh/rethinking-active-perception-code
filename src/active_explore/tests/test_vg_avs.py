"""CPU-only policy interface tests; no common hook or simulator required."""
from dataclasses import dataclass, field
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


SELECTORS = Path(__file__).resolve().parents[1] / "selectors"
PACKAGE = "_vg_avs_test_package"
package = ModuleType(PACKAGE)
package.__path__ = [str(SELECTORS)]
spec = importlib.util.spec_from_file_location(PACKAGE + ".vg_avs", SELECTORS / "vg_avs.py")
vg = importlib.util.module_from_spec(spec)
sys.modules[PACKAGE] = package
sys.modules[spec.name] = vg
spec.loader.exec_module(vg)


@dataclass
class Decision:
    action: str
    stop: bool = False
    cost: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)


class SelectorTests(unittest.TestCase):
    def test_prompt_native_actions_and_no_stop_contract(self):
        messages = vg.policy_messages("Where is it?", ["yes", "no"], [*vg.CAMERA_ACTIONS, "pickup"])
        self.assertIn("0.25", messages[0]["content"])
        self.assertIn("15 degrees", messages[0]["content"])
        self.assertIn("pickup", messages[0]["content"])
        self.assertEqual(messages[1]["content"][0], {"type": "image"})
        with self.assertRaises(ValueError):
            vg.action_system_prompt(["stop"])

    def test_strict_parse(self):
        self.assertEqual(vg.parse_action(' {"action": "move_left"} ', vg.CAMERA_ACTIONS), "move_left")
        for completion in ('{"action":"stop"}', '```json\n{"action":"move_left"}\n```',
                           '{"action":"move_left", "action":"move_right"}',
                           '{"action":"move_left","answer":"A"}', '{"action":null}',
                           '{"action":"fly"}', '[]', 'I choose move_left'):
            with self.assertRaises(ValueError, msg=completion):
                vg.parse_action(completion, vg.CAMERA_ACTIONS)

    def test_rigid_prompt_uses_single_public_test_object(self):
        actions = [*vg.CAMERA_ACTIONS, "pick up gift box", "put gift box inside small box", "put gift box inside large box"]
        native = vg.policy_messages("Which container for the gift box and ball?", ["large box", "small box"], actions)
        fitted = vg.policy_messages("Which container does the gift box best fit inside?", ["small box", "large box"], actions)
        self.assertEqual(native, fitted)
        self.assertNotIn("ball", native[1]["content"][1]["text"])

    def test_selector_replaces_action_only_and_uses_shared_prompt(self):
        module = ModuleType(PACKAGE + ".base")
        module.Decision = Decision
        bodies = []
        def transport(body):
            bodies.append(body)
            return {"choices": [{"finish_reason": "stop", "message": {"content": '{"action":"move_left"}'}}],
                    "usage": {"total_tokens": 42}}
        selector = vg.VGAVSSelector(transport=transport)
        selector.reset({"payload": {"ground_truth": "SECRET"}})
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {PACKAGE + ".base": module}):
            path = Path(directory) / "current.png"
            path.write_bytes(b"current frame")
            ctx = SimpleNamespace(question="Which object?", options=["a", "b"], actions=list(vg.CAMERA_ACTIONS),
                                  image_path=path, proposed={"action": "move_forward", "answer": "a", "confidence": .4})
            decision = selector.select(ctx)
        self.assertFalse(selector.replaces_stop)
        self.assertFalse(decision.stop)
        self.assertEqual(decision.action, "move_left")
        self.assertEqual(ctx.proposed["action"], "move_forward")
        self.assertEqual(decision.cost["scoring_calls"], 1)
        self.assertNotIn("SECRET", json.dumps(bodies))
        self.assertFalse(bodies[0]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(bodies[0]["messages"][0]["content"], vg.action_system_prompt(ctx.actions))
        self.assertTrue(bodies[0]["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_truncation_fails_without_fallback(self):
        module = ModuleType(PACKAGE + ".base")
        module.Decision = Decision
        selector = vg.VGAVSSelector(transport=lambda body: {"choices": [{"finish_reason": "length"}]})
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {PACKAGE + ".base": module}):
            path = Path(directory) / "current.png"
            path.write_bytes(b"frame")
            with self.assertRaises(ValueError):
                selector.select(SimpleNamespace(question="q", options=["a"], actions=["move_left"], image_path=path))


if __name__ == "__main__":
    unittest.main()
