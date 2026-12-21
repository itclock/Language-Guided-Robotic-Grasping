"""The confirmation summary and diagnostic hash must describe the same A policy."""
import ast
from pathlib import Path
import unittest

PACKAGE=Path(__file__).resolve().parents[1]/'robot_grasp_orchestrator'


class PlanNoticeTests(unittest.TestCase):
    def test_fixed_plan_hash_contains_no_lift_cleanup_and_loss_policy(self):
        tree=ast.parse((PACKAGE/'fixed_contact_diagnostic.py').read_text(encoding='utf-8-sig'))
        run=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='run')
        serial=next(n for n in ast.walk(run) if isinstance(n,ast.Assign) and any(
            isinstance(t,ast.Name) and t.id=='serial' for t in n.targets))
        values={k.arg:ast.literal_eval(k.value) for k in serial.value.keywords if k.arg in
            ('grasp_quality_policy','no_grasp_finish','post_attachment_loss_finish')}
        self.assertEqual(values,dict(grasp_quality_policy='bilateral_before_lift_then_score_at_lift_end',
            no_grasp_finish='end_monitor_then_open_at_descend_endpoint_without_lift',
            post_attachment_loss_finish='revoke_hold_finish_frozen_lift_then_open'))
        digest_line=next(n.lineno for n in ast.walk(run) if isinstance(n,ast.Call) and
            isinstance(n.func,ast.Attribute) and n.func.attr=='sha256' and any(
                isinstance(v,ast.Name) and v.id=='serial' for v in ast.walk(n)))
        confirm_line=next(n.lineno for n in ast.walk(run) if isinstance(n,ast.Call) and
            isinstance(n.func,ast.Name) and n.func.id=='confirm_exact_simulation_plan')
        self.assertLess(serial.lineno,digest_line)
        self.assertLess(digest_line,confirm_line)

    def test_diagnostic_displays_the_bound_policy_before_confirmation(self):
        tree=ast.parse((PACKAGE/'fixed_contact_diagnostic.py').read_text(encoding='utf-8-sig'))
        run=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='run')
        printed={n.slice.value for n in ast.walk(run) if isinstance(n,ast.Subscript) and
            isinstance(n.value,ast.Name) and n.value.id=='serial' and isinstance(n.slice,ast.Constant)}
        self.assertTrue({'grasp_quality_policy','no_grasp_finish','post_attachment_loss_finish'}<=printed)

    def test_both_model_backends_see_no_lift_notice_before_the_y_n_gate(self):
        tree=ast.parse((PACKAGE/'grasp_cli.py').read_text(encoding='utf-8-sig'))
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        gate=next(n.lineno for n in ast.walk(main) if isinstance(n,ast.Call) and
            isinstance(n.func,ast.Name) and n.func.id=='confirm_exact_simulation_plan')
        notice=next(n for n in ast.walk(main) if isinstance(n,ast.Call) and
            isinstance(n.func,ast.Name) and n.func.id=='print' and any(
                isinstance(a,ast.Constant) and isinstance(a.value,str) and 'NO LIFT' in a.value for a in n.args))
        self.assertLess(notice.lineno,gate)
        text=notice.args[0].value
        self.assertIn('descend endpoint',text)
        self.assertIn('open',text)


if __name__=='__main__':unittest.main()
