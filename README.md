# 语言引导的机械臂仿真抓取

输入 `the colorful cube`，让 UR3 在五种物品里找到彩色方块并抓起。系统使用 Unity、PyTorch、ROS 2 和 MoveIt 2。

![同一张图上的彩色方块标注、原模型预测和微调后预测](assets/results/cube_pair.jpg)

**左图为标注，中图为原模型，右图为微调后模型。** 输入 `colored cube` 时，原模型选中了黄盒，微调后选中方块。这张图的 Mask IoU 从 0 提升到 0.967。[五类对照图](assets/results/five_targets.jpg) · [失败样例](assets/results/errors.jpg)

| 实验 | 原模型 → 微调后 Mask macro IoU | 数据范围 |
| --- | ---: | --- |
| [独立测试 · `frozen_42`](experiments/finetuning/core_test.json) | **0.3668 → 0.8383** | 3 个留出布局，6 张图，90 条请求 |
| [配对复测 · `vision_layer4_frozen_42`](experiments/model_comparison/pairs.csv) | **0.3705 → 0.8071** | 另采 6 个布局，12 张图，每套权重 180 条请求 |

## 从识别到抬升

| Unity 相机输入 | 目标掩膜叠加 |
| --- | --- |
| ![抓取前的 RGB 图像](assets/demo/input_rgb.jpg) | ![黄色掩膜覆盖方块，蓝色预测框偏左](assets/demo/prediction_overlay.jpg) |

这次仿真中，预测框偏左，分割掩膜覆盖了方块。FGC-GraspNet 根据目标掩膜和深度生成抓取候选，MoveIt 2 完成规划。WSG 夹爪连续 20 个物理步确认双指接触后启用辅助附着，方块抬升 **80.2 mm**，结束时仍在夹持。[单次执行记录](experiments/grasp_validation/cube_excerpt.txt)

![根据同一次执行日志绘制的动作时间线](assets/demo/execution.png)

## 我的工作

我和合作者共同开发这套仿真系统。我负责视觉模型适配、微调与对照评估，参与 ROS 2 通信、运动规划、标定、夹爪调试和抓取验证。AI 辅助了代码编写、日志分析与结果复核。

[微调策略](vision/training/stage1/native.py) · [ROS 2 编排](ros2_ws/src/robot_grasp_orchestrator/robot_grasp_orchestrator/orchestrator_node.py) · [MoveIt 2 规划](ros2_ws/src/robot_moveit_backend/src/moveit_plan_server.cpp) · [夹爪控制](unity/Scripts/Gripper/WSG/WsgAsymmetricClosureGuard.cs) · [实验与排错](experiments/README.md)

## 在 CPU 上复算配对复测结果

```bash
python -m pip install -r requirements.txt
python tools/evaluate_masks.py
```

脚本读取 360 份历史预测和 60 份标注，逐条核对 IoU。预期输出为 `macro  0.3705  0.8071` 和 `Verification: PASS`。完整仿真和训练所需的外部资源见[来源说明](THIRD_PARTY.md)。
