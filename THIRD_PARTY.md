# 工程范围与来源

仓库提供团队开发的训练适配代码、ROS 2 源码、Unity 运行脚本和精选实验记录。离线评测可直接运行。完整训练和仿真还需要原工程的 DatasetLab 数据导出工具、训练集、模型权重、Unity 场景及机器人资源。

| 模块 | 来源与使用范围 |
| --- | --- |
| 视觉与抓取 | 基于 Lu 等人的 VL-Grasp（IROS 2023），使用 [RoboRefIt](https://luyh20.github.io/RoboRefIt.github.io/)、[RefTR](https://github.com/ubc-vision/RefTR) 和 [FGC-GraspNet](https://github.com/luyh20/FGC-GraspNet)。展示仓库收录适配、训练、评估和框头校准代码，配置路径已改为相对路径。 |
| 仿真 | 工程起点为 Unity Technologies 的 [Robotics Object Pose Estimation](https://github.com/Unity-Technologies/Robotics-Object-Pose-Estimation)。[场景截图](assets/demo/workcell.png) 中的环境材质使用 ambientCG 的 Plastic013A、Plastic008、Terrazzo001、Plastic010、Metal032。[材质许可](https://docs.ambientcg.com/license/) |
| ROS 2 | 九个包的 `package.xml` 标注 Apache-2.0，随附[许可文本](ros2_ws/LICENSE)。展示副本将主机默认地址改为回环地址，WSG 可视网格需要[原工程资源](ros2_ws/src/robot_openloop_description/meshes/README.md)。 |
| 实验数据 | 图片和掩膜取自项目的 Unity 仿真与模型输出。时间线、接触图和训练曲线依据归档记录绘制。两组视觉实验均使用同一房间和五种资产，抓取记录仅代表各次仿真执行。 |
