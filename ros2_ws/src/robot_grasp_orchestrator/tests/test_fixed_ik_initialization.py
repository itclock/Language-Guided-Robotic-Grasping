"""Initialization is not a result-branch certificate; keep actual result gates."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

NAMES=tuple('joint_'+str(i) for i in range(6))
AUTHORED=(.2,)*6


def method():
    source=Path(__file__).resolve().parents[1]/'robot_grasp_orchestrator/fixed_contact_diagnostic.py'
    owner=next(n for n in ast.parse(source.read_text(encoding='utf-8-sig')).body if isinstance(n,ast.ClassDef) and n.name=='FixedContactDiagnostic')
    function=next(n for n in owner.body if isinstance(n,ast.FunctionDef) and n.name=='_fixed_pregrasp_joint_goal')
    def request_ik():return NS(ik_request=NS(robot_state=NS(joint_state=NS()),timeout=NS()))
    def request_fk():return NS(header=NS(),robot_state=NS(joint_state=NS()))
    def finite(values,length,label):
        if len(values)!=length or not all(math.isfinite(float(v)) for v in values):raise ValueError(label)
        return tuple(float(v) for v in values)
    namespace=dict(math=math,GetPositionIK=NS(Request=request_ik),GetPositionFK=NS(Request=request_fk),
        CANONICAL_JOINT_NAMES=NAMES,FIXED_PREGRASP_IK_SEED=AUTHORED,finite_vector=finite,
        normalize_quaternion=lambda values:tuple(values))
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
    return namespace[function.name]


class InitializationTests(unittest.TestCase):
    def solve(self,solutions,*,fk_error=False):
        pose=NS(position=NS(x=.1,y=.2,z=.3),orientation=NS(x=0.,y=0.,z=0.,w=1.))
        target=NS(pose=pose)
        calls=[]
        node=NS(fixture_ik='ik',fixture_fk='fk',_complete_state=lambda values:dict(joint_names=NAMES,positions=values))
        def service(client,request,name):
            if client=='ik':
                calls.append(tuple(request.ik_request.robot_state.joint_state.position))
                value=solutions[len(calls)-1]
                if value is None:return NS(error_code=NS(val=-31))
                return NS(error_code=NS(val=1),solution=NS(joint_state=NS(name=NAMES,position=value)))
            if fk_error:return NS(error_code=NS(val=-31),pose_stamped=[])
            return NS(error_code=NS(val=1),pose_stamped=[NS(header=NS(frame_id='base_link'),pose=pose)])
        node._call_service=service
        try:return method()(node,(0.,)*6,target),calls,None
        except Exception as error:return None,calls,error

    def test_measured_seed_is_tried_first_not_the_nearby_authored_seed(self):
        goal,calls,error=self.solve([(.1,)*6])
        self.assertIsNone(error)
        self.assertEqual(calls,[(0.,)*6])
        self.assertAlmostEqual(goal[0],.1)

    def test_existing_authored_seed_fallback_after_no_solution(self):
        goal,calls,error=self.solve([None,(.1,)*6])
        self.assertIsNone(error)
        self.assertEqual(calls,[(0.,)*6,AUTHORED])

    def test_actual_large_jump_still_rejected_and_bounded_to_two_initializations(self):
        goal,calls,error=self.solve([(math.pi,)*6,(math.pi,)*6])
        self.assertIsNone(goal)
        self.assertEqual(len(calls),2)
        self.assertIn('3rad',str(error))

    def test_large_first_result_can_only_use_existing_bounded_fallback(self):
        goal,calls,error=self.solve([(math.pi,)*6,(.15,)*6])
        self.assertIsNone(error)
        self.assertEqual(len(calls),2)
        self.assertAlmostEqual(goal[0],.15)

    def test_equivalent_revolute_value_is_not_a_fake_large_jump(self):
        goal,calls,error=self.solve([(2*math.pi+.1,)*6])
        self.assertIsNone(error)
        self.assertAlmostEqual(goal[0],.1)

    def test_independent_fk_check_is_not_skipped(self):
        goal,calls,error=self.solve([(.1,)*6],fk_error=True)
        self.assertIsNone(goal)
        self.assertIn('FK',str(error))


if __name__=='__main__':unittest.main()
