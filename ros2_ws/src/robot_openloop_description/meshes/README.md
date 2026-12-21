# WSG 可视网格

`wsg_gripper.xacro` 的 `<visual>` 引用 `wsg_50_110/body_visual.stl` 和 `wsg_50_110/finger_flat_visual.stl`。展示仓库保留网格引用和独立的碰撞几何，渲染这两个可视部件需要原工程中有使用授权的 STL 资源。离线几何测试直接读取 Xacro 的尺寸字段。
