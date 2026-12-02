"""Action menus expanded from the task prompts."""
from copy import deepcopy
import json
import unittest
import jsonschema
from native_action_domain import public_action_domain
from native_goal_feedback import CAMERA_ACTIONS, ContractError, response_schema

STACK="""pick up <object> | place <object> on top of <object> | place <object> on the floor
Use only object names from this list: ['small box', 'bottle', 'can']"""
RIGID="""Object to place: toy car
Containers: small basket; medium basket; large basket
pick up <object> | put <object> inside <container>"""


class ActionDomainTests(unittest.TestCase):
    def test_all_camera_only_families_keep_ten_actions(self):
        from tasks._registry import SMALL_TASK_MODULES
        from native_action_domain import PHYSICAL_TASKS
        camera_only={v.rsplit('.',1)[-1] for v in SMALL_TASK_MODULES.values()}-PHYSICAL_TASKS
        self.assertEqual(len(camera_only),13)
        for name in camera_only:
            domain,_=public_action_domain(name,'Camera instructions')
            self.assertEqual(domain,{'type':'string','enum':list(CAMERA_ACTIONS)})

    def test_stacking_all_bindings_and_reset_not_just_cameras(self):
        domain,menu=public_action_domain('stacking_stability',STACK)
        self.assertEqual(len(domain['enum']),25)
        self.assertIn('pick up small box',domain['enum'])
        self.assertIn('place bottle on top of can',domain['enum'])
        self.assertIn('place small box on the floor',domain['enum'])
        self.assertIn('place can on top of can',domain['enum'])
        self.assertEqual(menu['public_bindings'],['small box','bottle','can'])

    def test_rigid_all_containers_not_answer_selected(self):
        domain,_=public_action_domain('rigid_containment',RIGID)
        self.assertEqual(len(domain['enum']),14)
        for size in ('small','medium','large'):
            self.assertIn(f'put toy car inside {size} basket',domain['enum'])

    def test_static_physical_verbs_not_dropped(self):
        for task,text,expected in [('inclined_plane','put_on_slope',['put_on_slope']),
                                   ('material_transparency','pickup | pour',['pickup','pour'])]:
            domain,_=public_action_domain(task,text)
            self.assertEqual(domain['enum'][10:],expected)

    def test_missing_or_changed_physical_binding_fails_closed(self):
        for task,text in [('stacking_stability',STACK.replace("['small box', 'bottle', 'can']","[]")),
                          ('stacking_stability',STACK.replace('pick up <object>','different action')),
                          ('rigid_containment','Containers: basket'),
                          ('inclined_plane','cameras only'),('material_transparency','pickup only')]:
            with self.subTest(task=task),self.assertRaises((ContractError,ValueError)):
                public_action_domain(task,text)

    def test_unknown_physical_menu_and_unevaluated_task_fail_closed(self):
        for task,text in [('linear_alignment','pick up <object>'),('future_task','actions')]:
            with self.assertRaises(ContractError):public_action_domain(task,text)

    def test_bound_names_cannot_execute_python(self):
        with self.assertRaises((ValueError,ContractError)):
            public_action_domain('stacking_stability',STACK.replace("['small box', 'bottle', 'can']","__import__('os').abort()"))

    def test_no_pattern_no_state_filter_and_repeatable(self):
        first=public_action_domain('stacking_stability',STACK)
        self.assertEqual(first,public_action_domain('stacking_stability',STACK))
        schema=response_schema(None,submission_domain={'type':'string','enum':['yes','no']},action_domain=first[0])
        self.assertNotIn('"pattern"',json.dumps(schema));self.assertNotIn('"if"',json.dumps(schema))
        left,right=deepcopy(schema['anyOf'])
        for side in (left,right):
            side['properties'].pop('action');side['properties'].pop('answer')
        self.assertEqual(left,right)

    def test_unlisted_command_and_cross_field_violations_fail(self):
        from test_common_controls import decision
        domain,_=public_action_domain('stacking_stability',STACK)
        schema=response_schema(None,submission_domain={'type':'string','enum':['yes']},action_domain=domain)
        for action in domain['enum']:jsonschema.validate(decision(action),schema)
        jsonschema.validate(decision('stop','yes'),schema)
        for value in (decision('invented'),decision('stop',None),decision('move_up','yes')):
            with self.assertRaises(jsonschema.ValidationError):jsonschema.validate(value,schema)

    def test_menu_and_domain_are_detached_from_other_calls(self):
        domain,menu=public_action_domain('stacking_stability',STACK)
        before=deepcopy(menu);domain['enum'].append('invented')
        self.assertEqual(menu,before)
        self.assertNotEqual(public_action_domain('stacking_stability',STACK)[0],domain)


if __name__=='__main__':unittest.main()
