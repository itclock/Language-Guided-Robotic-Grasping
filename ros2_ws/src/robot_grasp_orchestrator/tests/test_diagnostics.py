import unittest

from robot_grasp_orchestrator.diagnostics import (
    classify_prepare_failure,
    format_prepare_failure,
)


class PlanningContractError(RuntimeError):
    pass


class DiagnosticsTests(unittest.TestCase):
    def test_scene_lease_expiry_has_specific_code_and_stage(self):
        error = RuntimeError("Scene lease became invalid during replan: expired")
        self.assertEqual(classify_prepare_failure(error), "SCENE_LEASE_EXPIRED")
        self.assertEqual(
            format_prepare_failure("REVALIDATE_SCENE_LEASE", error),
            "code=SCENE_LEASE_EXPIRED stage=REVALIDATE_SCENE_LEASE: "
            "Scene lease became invalid during replan: expired",
        )

    def test_planning_contract_uses_stable_code(self):
        self.assertEqual(
            classify_prepare_failure(PlanningContractError("snapshot mismatch")),
            "PLANNING_CONTRACT_FAILED",
        )

    def test_unknown_failure_does_not_trigger_extra_work(self):
        self.assertEqual(
            format_prepare_failure("CROG_INFERENCE", RuntimeError("boom")),
            "code=PREPARE_FAILED stage=CROG_INFERENCE: boom",
        )


if __name__ == "__main__":
    unittest.main()
