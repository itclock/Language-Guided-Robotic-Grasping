# 实验与排错

## 视觉微调

同一仿真房间内使用五种物品，按布局将训练、验证、测试划分为 18 / 3 / 3。先按种子 42 的验证结果锁定 `frozen_42`，随后补做三个种子的对照。BERT 全冻结的验证均值为 0.7935，全部解冻为 0.8063。保留原先锁定的测试候选。[对照数据](finetuning/validation.json) · [冻结与优化器分组](../vision/training/stage1/native.py)

固定 BERT 后解冻 ResNet-50 的 `layer4`，种子 42 的验证 IoU 从 0.8183 降到 0.8025，三个种子的配对平均变化为 +0.0099。下图来自这次 1,200 步训练，最佳验证点在第 1,150 步。[训练记录](finetuning/layer4_run.json) · [曲线数据](finetuning/layer4_curve.csv)

![分割与框预测的验证曲线](../assets/results/validation.png)

配对复测使用这份 `layer4` 权重。在每个布局和目标内平均两个视角、三种表达的 IoU，再平均布局，最后对五类取宏平均。黄盒有 30/36 条请求选对目标，但只有 18/36 条达到 Mask IoU ≥ 0.5，主要问题是轮廓漏分。[评测协议与逐类结果](model_comparison/protocol.json) · [逐条对照](model_comparison/pairs.csv)

## 规划通过后，方块为什么没有抬起来？

11 月 21 日的一次尝试中，规划和预检都通过了。闭合末尾 64 步里，右指接触断续，双指最长只连续接触 3 步，低于要求的 20 步。控制器在下降终点张开夹爪。[接触采样](grasp_validation/contact_tail.csv)

![左指持续接触，右指间断接触](../assets/demo/contact.png)

团队将接触恢复时限从 0.25 秒延至 1 秒。新候选完成约 80 mm 抬升，候选也发生了变化，单次复测无法单独量化时限调整的效果。[两次记录](grasp_validation/cube_contact.json) · [夹爪近景](../assets/demo/gripper.png)

11 月 25 日首页方块案例使用 `vision_layer4_frozen_42` 和原始 FGC 抓取权重。下方文件可按同一个计划核对相机、候选、执行和最终附着状态。抬升数值来自执行日志，图片记录抓取前的感知结果。[记录与相机内参](grasp_validation/cube_lift.json) · [动作时间戳](grasp_validation/cube_events.csv) · [深度图](../assets/demo/input_depth_mm.png) · [掩膜](../assets/demo/target_mask.png)

## 另外两次排错

- **MoveIt 等不到关节状态。** 控制节点发现 Unity 会话变化，旧规划起点失效。重启通信链后重新同步并验证当前会话的关节状态。[日志摘录](grasp_validation/joint_state_excerpt.txt) · [状态发布逻辑](../ros2_ws/src/robot_control_server/robot_control_server/wsg_state_publisher.py)
- **梨的四次规划请求。** 三次因 IK、工作区或路径检查被拒，一次预检通过后等待了 30.812 秒，超过当时的 30 秒授权期。四次均停在抓取运动之前。后续版本将授权期调整为 90 秒。[规划记录](grasp_validation/pear_planning.json) · [预检策略](../ros2_ws/src/robot_grasp_orchestrator/robot_grasp_orchestrator/preflight_policy.py)
