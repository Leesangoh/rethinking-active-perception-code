"""Rewrite the task prompt's per-round answer/confidence/stop clauses and output
format for the Goals/review harness; mirror tasks get a fixed guidance block.

The task's own evidence rules are kept. A confidence clause that no rule
handles raises.
"""
from __future__ import annotations

import re
from native_goal_feedback import ContractError


MIRROR_TASKS = frozenset({"spatial_relations", "reflection_authoring", "correspondence"})
MIRROR_GUIDANCE = """MIRROR OBSERVATION GUIDANCE
A planar mirror forms a virtual image behind its surface from light reflected by a real object on the observer-facing side; the real object is not located at or behind the mirror.
Reflected content changes relative to the mirror frame as the camera moves sideways, and a reflected object cannot be approached by moving through the mirror.
For a which-is-closer question, you MUST locate the real objects directly and compare their distances to the stated observation position; apparent size or vertical position in the mirror is not distance evidence.
For an is-X-visible-in-the-mirror question, you MUST examine the mirror surface and its boundary from meaningfully different positions and heights, and you MUST NOT answer no until that evidence is decisive.
For correspondence, you MUST identify the real candidate whose relation to the reflected item remains consistent across meaningfully different viewpoints; you MUST NOT infer left, middle, or right from a single frame, and do not assume a fixed left-right mapping.
A small sideways displacement is rarely decisive. You MUST NOT stop merely because you have taken one extra view; keep changing position and viewing angle until the evidence is decisive or the round budget is nearly exhausted.
For these three mirror tasks, these evidence requirements are an explicit exception to the general tool-contract statement that no additional viewpoint is compulsory."""

REFLECTION_CHECK_PROCEDURE = """REFLECTION CHECK PROCEDURE
The question is about the instance of the named object that is visible in the FIRST image. That instance is either a reflection in a planar mirror or a directly visible real object. Your final answer MUST be about that first-image instance, not about whatever is in front of you later.
The mirror in this room is a thin bounded panel. Seen head-on, its reflection looks like an opening into a room; the panel and its edges become visible only from an oblique viewpoint.
Before answering you MUST complete this procedure: (1) move_backward at least 2 times; (2) move_left at least 2 times, then turn_right 1-2 times so that you view the panel at an angle; (3) move_right at least 4 times, then turn_left 1-2 times so that you view the panel at an angle from the other side; (4) from each oblique view, check whether the named object's image lies inside a bounded panel whose edges clip the scene behind it, and whether the scene inside the panel is a mirror image of the room you are standing in (turn around if needed to compare).
Evidence that does NOT distinguish a reflection from a real object: floor contact, shadows, consistent perspective or parallax of the reflected room, and moving closer. A reflected room has all of these. You MUST NOT use them as evidence that the object is real.
Decisive evidence for "Yes" (seen through the mirror): the object's image is inside a bounded panel that clips at its edges, or its surroundings are a mirror image of the room you are in, or text on it is reversed. Decisive evidence for "No": the object lies outside any panel boundary and its surroundings continue seamlessly into the room you are standing in.
You MUST NOT stop before completing the procedure unless the round budget is nearly exhausted."""


def transform_native_prompt(before: str, task_name: str | None = None) -> str:
    lines = before.splitlines()
    output = []
    in_json = False
    for index, line in enumerate(lines, 1):
        new = line
        stripped = line.strip()
        # Native examples contain angle-bracket pseudo-JSON, not parseable JSON.
        starts_json = '{"action"' in line or stripped == "{"
        if starts_json:
            in_json = True
        if in_json:
            fields = re.findall(r'"(action|answer|choice_letter|choice_text)"\s*:\s*([^\n]*?)(?=,\s*"\w+"\s*:|,\s*$|\s*}\.?\s*$|$)', line)
            preserved = []
            for key, value in fields:
                if key == "action":
                    if "move_forward" in value or "pick up" in value:
                        preserved.append("Native command syntax (unchanged): " + value.rstrip(","))
                elif key == "answer":
                    preserved.append("Final answer format (on stop only): " + value.rstrip(","))
                elif key == "choice_letter":
                    preserved.append("Final answer: select one listed choice letter or its text.")
            new = "\n".join(preserved)
            if "}" in line:
                in_json = False
        else:
            # Split mixed evidence/confidence clauses before removing pure gates.
            new = re.sub(r"Output confidence\s*(?:>=|above)\s*[\d.]+ only if (.+)",
                         r"Before submitting, verify that \1", new, flags=re.I)
            new = re.sub(r"Only give a conclusive answer when confidence >= [\d.]+ and (.+)",
                         r"Before submitting, ensure that \1", new, flags=re.I)
            new = re.sub(r"Default to 'unsure' unless confidence reaches [\d.]+ and (.+)",
                         r"Before submitting, ensure that \1", new, flags=re.I)
            new = re.sub(r"Do not output confidence above [\d.]+ for yes unless (.+)",
                         r"Submit yes only if \1", new, flags=re.I)
            new = new.replace("answer no with high confidence", "conclude no")
            # Inclined-plane definitions share a line with a low-confidence rule.
            new = re.sub(r'Output answer="unsure" and confidence < [\d.]+ if not yet sure\.',
                         'If not yet sure, continue observing instead of submitting.', new)
            new = new.replace("STRICT CONFIDENCE RULES:", "EVIDENCE RULES:")
            new = new.replace("CONFIDENCE RULES:", "EVIDENCE RULES:")
            new = new.replace("when confident.", "when submitting.")
            new = new.replace("The answer field must always be", "On stop, the answer must be")
            content = re.sub(r"^\s*(?:[-*]|\d+\.)\s*", "", new)
            if re.match(r"(?:Before step \d+,|Stop when confidence is|Do not stop early unless confidence|"
                        r"If confidence reaches|Confidence threshold to|Only give a conclusive answer when confidence is high)",
                        content, re.I):
                new = ""
            elif (re.search(r"Output\s+(?:EXACTLY|ONLY|only)\b.*JSON|Always output valid JSON|JSON only\. Output exactly", content)
                  or content == "Always include all five fields."):
                new = ""
            elif content == "At every step, choose ONE camera action and provide your current best answer.":
                new = "Choose a permitted action when more evidence is needed, or submit with stop."
            else:
                revised = re.sub(r"answer 'not sure' and keep exploring", "keep exploring without submitting", new)
                revised = revised.replace("You may say 'not sure' if genuinely uncertain. Continue exploring to gather evidence.",
                                          "If genuinely uncertain, continue exploring to gather evidence.")
                revised = revised.replace("If uncertain, answer 'not sure' and continue exploring instead of guessing too early.",
                                          "If uncertain, continue exploring instead of guessing too early.")
                new = revised
        if re.search(r"\bconfidence\b", new, flags=re.I):
            raise ContractError(f"unhandled confidence clause at native line {index}: {new}")
        if new:
            output.append(new)
    if in_json:
        raise ContractError("unterminated native output example")
    after = "\n".join(output)
    if task_name == "reflection_authoring":
        guidance = REFLECTION_CHECK_PROCEDURE
    else:
        guidance = MIRROR_GUIDANCE if task_name in MIRROR_TASKS else None
    if guidance:
        after += "\n\n" + guidance
    return after
