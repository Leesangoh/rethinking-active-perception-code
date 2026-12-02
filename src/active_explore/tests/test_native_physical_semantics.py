"""Physical-action section of the harness prompt."""
from __future__ import annotations

import json

import pytest

from native_action_domain import public_action_domain
from native_goal_feedback import ContractError, load_prompt
from native_physical_semantics import physical_action_semantics


PROMPTS = {
    "stacking_stability": (
        "pick up <object> | place <object> on top of <object> | place <object> on the floor\n"
        "Use only object names from this list: ['small box', 'bottle', 'can']"
    ),
    "rigid_containment": (
        "Object to place: toy car\nContainers: small basket; large basket\n"
        "pick up <object> | put <object> inside <container>"
    ),
    "inclined_plane": "put_on_slope",
    "material_transparency": "pickup | pour",
}


@pytest.mark.parametrize("task", sorted(PROMPTS))
def test_all_physical_tasks_get_grounded_task_specific_section(task):
    prompt = PROMPTS[task]
    domain, menu = public_action_domain(task, prompt)
    section = physical_action_semantics(task, prompt, menu)
    assert menu["physical_actions"]
    for action in menu["physical_actions"]:
        assert action in domain["enum"] and json.dumps(action) in section
    for name in menu["public_bindings"]:
        assert name in prompt and json.dumps(name) in section
    assert "PERMITTED EXACT PHYSICAL COMMANDS" in section
    assert "success" in section.lower() and "failure" in section.lower()
    assert "@PHYSICAL_ACTION_SEMANTICS@" not in load_prompt(.25, 15, section)


def test_task_semantics_do_not_accept_cross_task_or_hidden_binding():
    prompt = PROMPTS["rigid_containment"]
    _domain, menu = public_action_domain("rigid_containment", prompt)
    with pytest.raises(ContractError):
        physical_action_semantics("stacking_stability", prompt, menu)
    altered = json.loads(json.dumps(menu))
    altered["public_bindings"].append("hidden correct container")
    with pytest.raises(ContractError):
        physical_action_semantics("rigid_containment", prompt, altered)


def test_camera_only_section_is_explicit():
    for task in ("geometric_configuration", "correspondence", "unobserved_change"):
        prompt = "camera prompt"
        domain, menu = public_action_domain(task, prompt)
        section = physical_action_semantics(task, prompt, menu)
        assert len(domain["enum"]) == 10
        assert menu["physical_actions"] == []
        assert "no physical command" in section.lower()


def test_executor_specific_edge_cases_are_disclosed():
    sections = {}
    for task, prompt in PROMPTS.items():
        _domain, menu = public_action_domain(task, prompt)
        sections[task] = physical_action_semantics(task, prompt, menu)
    assert "self-placement" in sections["stacking_stability"]
    assert "full ordered 30-frame" in sections["inclined_plane"]
    assert "executor-computed action camera" in sections["material_transparency"]
    assert "up to 30 sampled placements" in sections["rigid_containment"]
