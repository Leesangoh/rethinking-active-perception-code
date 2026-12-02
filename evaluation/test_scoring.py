"""CPU-only checks of the per-question scoring rules (python -m unittest discover -s evaluation)."""
import json
import os
import tempfile
import unittest
from unittest import mock

import scoring


class NormalisationTests(unittest.TestCase):
    def test_geometric_random_and_misspelling(self):
        rec = {'task': 'geometric_configuration', 'correct': False, 'ground_truth': 'random triangle'}
        self.assertEqual(scoring.normalized_correct(dict(rec, answer='random'), 'k'), 1)
        rec['ground_truth'] = 'isosceles'
        self.assertEqual(scoring.normalized_correct(dict(rec, answer='isoseles'), 'k'), 1)
        self.assertEqual(scoring.normalized_correct(dict(rec, answer='equilateral'), 'k'), 0)

    def test_abstention_uses_emitted_answer(self):
        rec = {'task': 'geometric_configuration', 'correct': None, 'answer': 'not sure', 'ground_truth': 'isosceles',
               'raw_text': '<think>...</think>{"answer": "isocles"}'}
        self.assertEqual(scoring.normalized_correct(rec, 'k'), 1)
        self.assertEqual(scoring.normalized_correct(dict(rec, raw_text=''), 'k'), 0)

    def test_long_term_navigation_full_route(self):
        question = ('1. Choose the next region to explore. kitchen 2. Choose the next region to explore. '
                    '[please fill in] You have reached the goal.')
        rec = {'task': 'long_term_navigation', 'correct': False, 'question': question, 'ground_truth': 'hallway'}
        self.assertEqual(scoring.normalized_correct(dict(rec, answer='kitchen|hallway'), 'k'), 1)
        self.assertEqual(scoring.normalized_correct(dict(rec, answer='kitchen|bedroom'), 'k'), 0)


class RigidTests(unittest.TestCase):
    choices = [{'display': 'small box'}, {'display': 'medium toy box'}, {'display': 'large crate'}]

    def test_size_word(self):
        rec = {'correct': None, 'answer': 'medium container', 'gt_display': 'medium toy box',
               'container_choices': self.choices}
        self.assertEqual(scoring.rigid_correct(rec), 1)
        self.assertEqual(scoring.rigid_correct(dict(rec, gt_display='large crate')), 0)
        ambiguous = self.choices + [{'display': 'medium bin'}]
        self.assertEqual(scoring.rigid_correct(dict(rec, container_choices=ambiguous)), 0)
        self.assertEqual(scoring.rigid_correct(dict(rec, answer='not sure')), 0)
        self.assertEqual(scoring.rigid_correct({'correct': True}), 1)


class StackingTests(unittest.TestCase):
    def test_certified_orders(self):
        key, orders = next(iter(scoring.stacking_orders().items()))
        rec = {'task': 'stacking_stability', 'correct': False, 'final_parsed': list(orders[0])}
        self.assertTrue(scoring.pooled_correct(rec, key))
        self.assertEqual(scoring.normalized_correct(rec, key), 1)
        rec['final_parsed'] = ['not', 'an', 'order']
        self.assertFalse(scoring.pooled_correct(rec, key))

    def test_missing_orders_file_fails(self):
        with mock.patch.object(scoring, 'STACKING_ORDERS', '/nonexistent/stacking_orders.json'), \
                mock.patch.object(scoring, '_stacking_orders', None):
            with self.assertRaises(FileNotFoundError):
                scoring.pooled_correct({'task': 'stacking_stability', 'answer': '1) a 2) b 3) c'}, 'k')


class LoaderTests(unittest.TestCase):
    def test_data_files(self):
        self.assertEqual(len(scoring.excluded_question_keys()), 72)
        self.assertEqual(len(scoring.stacking_orders()), 75)

    def test_load_verdicts(self):
        with tempfile.TemporaryDirectory() as root:
            def write(rel, rec):
                path = os.path.join(root, rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, 'w') as f:
                    json.dump(rec, f)
            base = {'source_json': '/data/json_clean/T/S/scene/room/q_001.json', 'task': 'connectivity'}
            write('connectivity/scene/room/q_001_answer.json', dict(base, correct=True))
            write('connectivity/scene/room/q_002_answer.json', dict(base, source_json='x/json_clean/q2', error='boom'))
            write('trajectories/connectivity/q_003_answer.json', dict(base, source_json='x/json_clean/q3', correct=True))
            self.assertEqual(scoring.load_verdicts(root), {'T/S/scene/room/q_001.json': (1, 'connectivity')})
        with self.assertRaises(FileNotFoundError):
            scoring.load_verdicts('/nonexistent/results')


if __name__ == '__main__':
    unittest.main()
