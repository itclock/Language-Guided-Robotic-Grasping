// Ground Truth 评分服务适配层。服务名使用 evaluation/*，避免与控制服务混淆。
using System;
using UnityEngine;
using VLA.RobotPlatform.Controllers;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;
using VLA.RobotPlatform.Protocol;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Services
{
    public class BeginEvaluationTrialService : IUnityService
    {
        private readonly GroundTruthEvaluationProvider provider;
        public string ServiceName { get { return "evaluation/begin_trial"; } }
        public BeginEvaluationTrialService(GroundTruthEvaluationProvider value) { provider = value; }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (provider == null) return ResponseMessage.Fail(request, "Evaluation provider is null.");
            try
            {
                BeginEvaluationTrialRequestData data =
                    JsonUtility.FromJson<BeginEvaluationTrialRequestData>(request.payload_json);
                BeginEvaluationTrialResponseData response = provider.BeginTrial(data.object_handle);
                if (!response.accepted) return ResponseMessage.Fail(request, response.message);
                return ResponseMessage.Ok(request, JsonUtility.ToJson(response));
            }
            catch (Exception ex) { return ResponseMessage.Fail(request, ex.Message); }
        }
    }

    public class ScoreEvaluationTrialService : IUnityService
    {
        private readonly GroundTruthEvaluationProvider provider;
        private readonly RobotGripperController gripper;
        public string ServiceName { get { return "evaluation/score_trial"; } }
        public ScoreEvaluationTrialService(
            GroundTruthEvaluationProvider value,
            RobotGripperController gripperController)
        {
            provider = value;
            gripper = gripperController;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (provider == null) return ResponseMessage.Fail(request, "Evaluation provider is null.");
            try
            {
                ScoreEvaluationTrialRequestData data =
                    JsonUtility.FromJson<ScoreEvaluationTrialRequestData>(request.payload_json);
                ScoreEvaluationTrialResponseData response = provider.ScoreTrial(data.trial_id, gripper);
                if (!response.valid) return ResponseMessage.Fail(request, response.message);
                return ResponseMessage.Ok(request, JsonUtility.ToJson(response));
            }
            catch (Exception ex) { return ResponseMessage.Fail(request, ex.Message); }
        }
    }
}
