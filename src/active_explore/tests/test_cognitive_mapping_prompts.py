from __future__ import annotations

import unittest

from tasks.cognitive_mapping import connectivity, long_term_navigation, regional_boundary


def payload(*, options, steps, question="Test question"):
    return {
        "scene": "test_scene",
        "question_data": {
            "question": question,
            "answer": options[0][0],
            "options": options,
            "steps": steps,
        },
    }


class LongTermNavigationPromptTest(unittest.TestCase):
    def test_single_option_group_uses_actual_route_step(self):
        record = payload(
            options=[["lobby_0", "kitchen_0", "corridor_1"]],
            steps=[
                {"step_id": 1, "filled_answer": "corridor_1"},
                {"step_id": 2, "filled_answer": "dining_room_0"},
                {
                    "step_id": 3,
                    "placeholder": "[please fill in]",
                    "answer": "lobby_0",
                    "options": ["lobby_0", "kitchen_0", "corridor_1"],
                },
            ],
        )
        prompt = long_term_navigation.build_system_prompt(record, 0.8, 1)
        self.assertIn("Route step 3 blank options: lobby_0, kitchen_0, corridor_1", prompt)
        self.assertIn('"answer": "<route_step_3_choice>"', prompt)
        self.assertNotIn("Step 1 options:", prompt)
        self.assertIn("Do not repeat a choice already filled into the route description.", prompt)

    def test_multiple_blanks_keep_real_step_ids_and_order(self):
        record = payload(
            options=[["left", "right"], ["back", "left"]],
            steps=[
                {"step_id": 1, "target_region": "corridor_0"},
                {"step_id": 2, "placeholder": "[please fill in]", "answer": "right", "choices": ["left", "right"]},
                {"step_id": 3, "target_region": "dining_room_0"},
                {"step_id": 4, "placeholder": "[please fill in]", "answer": "left", "choices": ["back", "left"]},
            ],
        )
        prompt = long_term_navigation.build_force_choice_prompt(record)
        self.assertIn("Route step 2 blank options: left, right", prompt)
        self.assertIn("Route step 4 blank options: back, left", prompt)
        self.assertIn('"answer": "<route_step_2_choice> | <route_step_4_choice>"', prompt)

    def test_option_blank_count_mismatch_fails_closed(self):
        record = payload(
            options=[["left", "right"]],
            steps=[
                {"step_id": 2, "placeholder": "[please fill in]", "answer": "right", "choices": ["left", "right"]},
                {"step_id": 4, "placeholder": "[please fill in]", "answer": "left", "choices": ["back", "left"]},
            ],
        )
        with self.assertRaisesRegex(ValueError, "Option groups do not match"):
            long_term_navigation.build_system_prompt(record, 0.8, 1)


class RegionalBoundaryPromptTest(unittest.TestCase):
    def test_rules_are_scoped_to_regional_boundary(self):
        record = {
            "scene": "test_scene",
            "question_data": {
                "question": "Are the switch and cabinet in the same region?",
                "answer": "Yes",
                "options": ["Yes", "No"],
            },
        }
        regional = regional_boundary.build_system_prompt(record, 0.8, 1)
        other_task = connectivity.build_system_prompt(record, 0.8, 1)
        marker = "a region means a named semantic room assignment"
        self.assertIn(marker, regional)
        self.assertNotIn(marker, other_task)
        self.assertIn("Failure to find a queried object is not evidence", regional)


if __name__ == "__main__":
    unittest.main()
