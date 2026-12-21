<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# 一次规划请求的完整走读

本文用一个具体请求，把 Rust 移植版从“测得的关节角 + 一个工具位姿目标”到
“一条可下发的关节轨迹”的每一跳拆开：谁调谁、张量什么形状、失败落在哪个状态。

配套文档：

* [`RUST_ARCHITECTURE.md`](RUST_ARCHITECTURE.md) —— 分层、每个 crate 的公开面。
* [`README.md`](README.md) —— 构建与命令速查。

> 本文的配置默认值、函数签名与状态枚举均取自当前源码
> （`crates/curobo-motion/src/planner.rs`、`crates/curobo-solver/src/{solver,trajopt,config}.rs`、
> `crates/curobo-collision/src/{scene,storage,primitive}.rs`）。
> 若代码与本文冲突，以代码为准。

---

## 1. 场景

用 Piper 6-DoF 机械臂复现控制页里的典型请求：工作台上立着一根柱子，
用户点击工作平面选了一个目标点，希望机械臂**绕开柱子**把夹爪中心移过去。

| 输入 | 值 |
| --- | --- |
| 机器人 | Piper，6 个主动关节，`dof = 6` |
| 工具帧 | `gripper_center`（`link6` 沿工具 +Z 平移 0.11 m 的固定帧） |
| 起点 | 实测关节角，6 个 `f32`（弧度） |
| 目标 | 夹爪中心位姿 `xyz = (0.30, -0.10, 0.12)` m，`wxyz = (1, 0, 0, 0)` |
| 障碍 | 桌面 cuboid `1.2 × 0.8 × 0.05`；柱子 cuboid `0.07 × 0.07 × 0.30` |
| 期望输出 | 一条 `[1, T, 6]` 的关节轨迹，满足限位、关节速度与碰撞裕度 |

选 Piper 只是为了让例子与已在跑的控制页对得上。Rust CLI 里的可运行示例固定用
Franka fixture（见 §8.1）；两者走的是**同一套** `MotionPlanner` 代码。

---

## 2. 全流程

```mermaid
sequenceDiagram
    participant App as 调用方
    participant MP as MotionPlanner
    participant IK as IkSolver
    participant TO as TrajOptSolver
    participant GR as BidirectionalRrt

    App->>App: 构造 artifact / model / kinematics / scene（一次性）
    App->>MP: MotionPlanner::new(kinematics, cfg)
    App->>MP: update_world(scene)
    App->>MP: warmup(&start, &goal, 1, true)
    App->>MP: plan_pose(&goal, &start, 2)

    MP->>MP: reorder_state(start)  按名字对齐关节顺序
    MP->>IK: solve_pose(goal, current, None, return_seeds=1)
    IK->>IK: 阶段① LM 位姿精修（num_seeds=32）
    IK->>IK: 阶段② L-BFGS + 碰撞代价
    IK-->>MP: IkResult { success, solution[B,K,D], 误差 }
    Note over MP: 全 false → status = Unreachable，直接返回

    MP->>TO: attempt 0：solve_cspace(start, goal_state)
    TO-->>MP: TrajOptResult::no_solution（直线路径撞柱子）

    MP->>GR: attempt 1：find_path(start, goal, BoundsValidator)
    GR-->>MP: waypoints（绕柱）
    MP->>TO: 逐段 solve_cspace 精修
    TO-->>MP: 各段 positions + cost + duration
    MP->>MP: 拼接成 [1, T, 6]

    MP-->>App: MotionPlannerResult { Success, positions, duration, attempts }
```

一句话概括：**`plan_pose` = 端点 IK + 关节空间避障规划**。位姿目标先被
IK 压成一个关节配置，之后所有碰撞与平滑都在关节空间里做。

---

## 3. 阶段 0：一次性装配

这一阶段只做一次，之后所有请求复用。

### 3.1 打开 artifact

```rust
use curobo_io::ArtifactBundle;
use curobo_model::KinematicsModel;
use curobo_kinematics::Kinematics;
use curobo_collision::{Cuboid, Scene, SceneCapacity};
use curobo_core::{Mat3, Se3, Vec3};

// 索引 → 8 份 manifest 的 schema → 每个张量的大小与 SHA-256
let bundle = ArtifactBundle::open("rust/fixtures/artifacts/franka")?;
```

`ArtifactBundle::open` 做三件事：

1. 解析索引 `artifact_fixture.json`（常量 `INDEX_FILE`）；
2. 校验 `kinematics / ik / rollout / trajopt / rrt / motion / mpc / mapper`
   八份 manifest 的 schema 版本（1 / 20 / 1 / 25 / 9 / 10 / 2 / 2）；
3. 校验张量字节数与校验和。任一处不一致 → `ArtifactError`，不降级。

### 3.2 建立模型与运动学

```rust
let model = KinematicsModel::from_robot_file(
    "curobo/content/configs/robot/piper_gripper_center.yml",
    "curobo/content/assets",
)?;
let dof = model.dof();                       // 6
let names = model.joint_names();             // 顺序即权威顺序
let kinematics = Kinematics::new(model.clone());
```

Piper 的配置在 `crates/curobo-py/examples/piper_gripper_center.yml`，关键是

```yaml
base_link: base_link
tool_frames: [gripper_center]
extra_links:
  gripper_center:
    joint_type: FIXED
    parent_link_name: link6
    fixed_transform: [0.0, 0.0, 0.11, 1.0, 0.0, 0.0, 0.0]   # xyz + wxyz
```

也就是说 TCP 是几何定义出来的固定帧，不是“末端再加偏移”的运行时补丁。
解析是纯的：不求值表达式、不擅自补默认值、不读环境变量。

### 3.3 建碰撞场景

```rust
let mut scene = Scene::new(SceneCapacity::default());   // {cuboid: 8, mesh: 2, ...}

let table = Cuboid::new(
    "table",
    Se3::new(Mat3::IDENTITY, Vec3::new(0.0, 0.0, -0.025)?)?,
    [1.2, 0.8, 0.05],
)?;
scene.add_cuboid(table)?;

let pillar = Cuboid::new(
    "pillar_2",
    Se3::new(Mat3::IDENTITY, Vec3::new(0.47, 0.03, 0.15)?)?,
    [0.07, 0.07, 0.30],          // 2r × 2r × h，保守包住半径 0.035 m 的圆柱
)?;
scene.add_cuboid(pillar)?;       // 返回 ObstacleHandle
```

三个要点：

* **容量是契约**。`Scene::new(SceneCapacity)` 一次分配完，查询期不分配；
  超出容量是 `SceneError`，不会静默丢弃障碍物。
* **柱子用方盒近似圆柱**，这是有意的保守化：方盒的每条边都包住圆柱，因此
  “方盒不碰”可推出“圆柱不碰”，而规划器只需要 cuboid 一种基元。
* **场景可整体替换**。移动柱子时不要试图增量修改，而是用同样容量重建
  `Scene` 再 `update_world`（§9）。

---

## 4. 阶段 1：构造本次请求的数据

每次请求只刷新这两个容器。

### 4.1 起点 `JointState`

```rust
use curobo_types::{JointState, Tensor};

// shape = [B, D] = [1, 6]；JointState 内部存成 [B, H, D]
let start = JointState::from_position(
    Tensor::new(&[1, dof], measured_radians.to_vec())?,
    Some(names.to_vec()),          // 名字必须与模型一一对应
)?;
```

* 名字必须给，且必须与模型顺序一致（或可被 `reorder` 对齐）。
  不给名字时调用方要自己对顺序负责，热路径上更容易出错。
* 速度/加速度默认为零。从运动中的机械臂规划时，应通过 `JointState`
  显式传入实测导数，而不是假装静止。

### 4.2 目标 `GoalToolPose`

```rust
use curobo_types::{GoalToolPose, Pose};

let pose = Pose::new(
    Tensor::new(&[1, 3], vec![0.30, -0.10, 0.12])?,    // xyz, 米
    Tensor::new(&[1, 4], vec![1.0, 0.0, 0.0, 0.0])?,   // wxyz, w ≥ 0
)?;
let goal = GoalToolPose::from_poses(
    &[("gripper_center".to_owned(), pose)],
    1,                                                  // num_goalset G = 1
)?;
```

* 四元数是 **`wxyz`**。来源若是 `xyzw`（多数 ROS/视觉库），必须先换序并归一化。
* 帧名必须是模型里的工具帧，否则 `IkError::UnknownToolFrame`。
* `G > 1` 表示“这一帧可以是这几个位姿之一”（例如抓取时绕工具轴的多个候选）；
  IK 会为每个链接挑选最近的 goal set。

### 4.3 形状一览

| 量 | 形状 | 本例 |
| --- | --- | --- |
| `start.position()` | `[B, H, D]` | `[1, 1, 6]` |
| `goal.position()` | `[B, H, L, G, 3]` | `[1, 1, 1, 1, 3]` |
| `goal.quaternion()` | `[B, H, L, G, 4]` | `[1, 1, 1, 1, 4]` |
| `IkResult.solution()` | `[B, K, D]` | `[1, 1, 6]` |
| `MotionPlannerResult.positions()` | `[B, T, D]` | `[1, T, 6]` |

把这张表记住，读日志时就不会把 `K`（返回解数）和 `G`（goal set）搞混。

---

## 5. 阶段 2：构造并预热规划器

### 5.1 配置

```rust
use curobo_motion::{MotionPlanner, MotionPlannerConfig};
use curobo_solver::TrajOptConfig;

let cfg = MotionPlannerConfig {
    trajopt: TrajOptConfig::default(),
    max_attempts: 2,
    outer_iterations: 1,
    graph_attempt_after: 1,
    stop_on_success: true,
    graph_samples_per_iteration: 4,
    graph_max_iterations: 200,
    graph_max_nodes_per_tree: 400,
    graph_cspace_resolution: 0.1,
    graph_fixed_steer_steps: 4,
    graph_sampler_seed: 11,
    edge_validation_steps: 8,
    collision_margin: 0.01,
    return_seeds: 1,
};
let mut planner = MotionPlanner::new(kinematics, cfg)?;
planner.update_world(scene);
```

`MotionPlannerConfig::default()` 的完整默认值：

| 字段 | 默认 | 作用 |
| --- | --- | --- |
| `max_attempts` | 2 | 一次请求内允许的尝试次数 |
| `graph_attempt_after` | 1 | 第几次尝试开始启用图种子（0 表示第一次就开） |
| `stop_on_success` | true | 首次成功即停止 |
| `outer_iterations` | 1 | 规划器层的外层细化次数 |
| `graph_samples_per_iteration` | 4 | 每轮图增长的 Halton 采样数 |
| `graph_max_iterations` | 200 | 一次图尝试的增长轮数上限 |
| `graph_max_nodes_per_tree` | 400 | 单棵树节点上限 |
| `graph_cspace_resolution` | 0.1 | 加权构型空间分辨率 |
| `graph_fixed_steer_steps` | 4 | 固定步长 steering 步数 |
| `graph_sampler_seed` | 11 | Halton 流的基种子 |
| `edge_validation_steps` | 8 | 边校验的细分步数 |
| `collision_margin` | 0.01 | 加在球半径上的最小裕度（米） |
| `return_seeds` | 1 | 每个端点问题返回的 IK 解数 |

`TrajOptConfig::default()`：

| 字段 | 默认 | 作用 |
| --- | --- | --- |
| `initial_max_iters` | 100 | 初始下降阶段迭代上限 |
| `finetune_max_iters` | 25 | 精修阶段迭代上限 |
| `outer_iterations` | 2 | 两阶段重复轮数 |
| `trajectory_steps` | 16 | 稠密采样数（含两端） |
| `knot_dt` | 0.1 | 样条结点名义间隔（秒） |
| `max_dt` | 0.05 | 结果插值允许的最大步长（秒） |
| `cspace_weight` | 1.0 | 关节空间/目标吸引权重 |
| `pose_weight` | 10.0 | 位姿残差权重 |
| `collision_weight` | 5.0 | 碰撞激活罚权重 |
| `collision_margin` | 0.01 | 判定不可行的激活距离 |
| `cost_tolerance` | 1e-6 | 判定收敛的改进阈值 |

### 5.2 规划器内部持有什么

`MotionPlanner::new` 里值得知道的三件事：

1. **唯一的 IK 求解器**藏在 `trajopt` 里（`trajopt.ik_mut()`）。
   `MotionPlanner` 已经拥有 IK，不要在同一模型上再建第二个 `IkSolver`。
2. 图配置**从规划器配置派生**：`max_extension_distance = resolution × steer_steps`，
   `similarity_threshold = resolution × 0.25`，`prm_connection_radius = resolution × 4`。
   所以调 `graph_*` 字段即可，不需要单独维护两份参数。
3. **结果槽与 scratch 在构造期分配**：`result_slots` 是 `REUSABLE_RESULT_SLOTS` 个
   预分配 `ResultSlot`，`scratch.positions` 长度是 `max_steps * dof`。稳态请求
   不分配新缓冲区。

### 5.3 预热

```rust
planner.warmup(&start, &goal, 1, true)?;
```

`warmup` 的目的不是“算出一个结果”，而是把**直接分支**和**图分支**都先跑一遍，
让首次的形状缓存、缓冲区扩容、图节点分配发生在计时之外。做性能测量时，
预热之前的所有耗时都必须排除。

### 5.4 一个容易被忽略的分支：scratch 快路径

`plan_pose` 开头有一句：

```rust
if self.can_use_scratch(goal, start, max_attempts) {
    return self.plan_pose_scratch(goal, start);
}
```

`can_use_scratch` 的条件是：

* `max_attempts == 1`；
* 第 0 次尝试就是 `Direct`（即 `graph_attempt_after > 0`）；
* goal 的工具帧集合与模型完全一致；
* goal 的位置张量是 5 维 `[1, 1, L, G, 3]`；
* 起点的名字与规划器一致、长度等于 `dof`。

满足时走零分配快路径：直接 `solve_pose_values` + `solve_cspace_values`，
**不会**尝试图搜索。本例 `max_attempts = 2`，因此不走这条路径，会进入完整
的“尝试循环”。这也是为什么示例默认用 2：既要绕障，又要保留图回退。

---

## 6. 阶段 3：`plan_pose` 内部

```rust
let result = planner.plan_pose(&goal, &start, 2)?;
```

### 6.1 关节顺序对齐

```rust
let start = self.reorder_state(start)?;   // 按 planner.joint_names() 重排
```

`JointState::reorder` 按名字重排；名字缺失或不匹配返回错误，不会静默错位。
之后的 `goal_state` 也用 `planner.joint_names()` 构造，保证全流程同一顺序。

### 6.2 端点 IK：`endpoint_config`

```rust
let ik = self.trajopt.ik_mut()
    .solve_pose(goal, Some(current), None, self.cfg.return_seeds)?;
let Some(index) = ik.success().iter().position(|flag| *flag) else {
    return Ok(None);                    // → 外层 Unreachable
};
let solution = ik.solution();           // [B, K, D]
let base = index * dof;
Ok(Some(solution.data()[base..base + dof].to_vec()))
```

`IkSolver::solve_pose` 内部是两阶段：

```
① run_seed_stage —— 位姿-only Levenberg-Marquardt
   种子：32 个（IkSolverCfg::num_seeds），来自 SeedManager 的确定性窗口
   可选前置：current_state（1 个）/ 调用方 seed_config
   每种子残差：工具位姿 + 每链接最近 goal set + 关节限位罚
   容差：position 0.005 m，orientation 0.05 rad
   若 exit_early 且整批成功率 ≥ 1.0 → 跳过②

② run_collision_stage —— L-BFGS
   代价 = 位姿（权重 1e4 / 500）+ 场景碰撞（5000）+ 自碰撞（5000）
   碰撞按 collision_activation_distance 软化

select_rows —— 按 [位姿误差, 距当前配置距离] 排序，每问题返回 K 行
```

本例目标点在柱子上方、可达，但机械臂若保持直线姿态会擦到柱子，所以：

* 阶段① 能找到满足位姿的关节解；
* 阶段② 把解推到“位姿仍满足、整臂离柱子更远”的构型；
* 返回的 `goal_state` 是**同一个末端位姿的不同关节解**——这正是 IK 有冗余
  自由度时的价值：给后续关节空间规划留出绕行余量。

如果 32 个种子全部失败，`success()` 全 `false`，`endpoint_config` 返回 `None`，
`plan_pose` 直接给出：

```rust
MotionPlannerStatus::Unreachable
```

注意这是**结果状态，不是 `Err`**。调用方应当读 `status()`，不要用 `?` 把
“规划不出来”当异常。

### 6.3 尝试循环

```rust
for attempt in 0..max_attempts {
    let kind = self.attempt_kind(attempt);   // attempt < graph_attempt_after ? Direct : Graph
    let candidate = match kind {
        AttemptKind::Direct => MotionPlannerResult::from_trajopt(&self.direct_attempt(...)?),
        AttemptKind::Graph  => self.graph_attempt(...)? 或 no_solution(NoSolution),
    };
    if candidate.any_success() && (best.is_none() || candidate.cost() < best.cost()) {
        best = Some(candidate);
        if stop_on_success { break; }
    }
}
```

`attempt_kind` 的判据是 `attempt < graph_attempt_after`。
本例 `graph_attempt_after = 1`，于是：

| attempt | 类型 | 本例结果 |
| --- | --- | --- |
| 0 | `Direct` | 直线插值穿过柱子 → `no_solution` |
| 1 | `Graph` | RRT 绕柱 + 分段精修 → `Success` |

### 6.4 尝试 0：直接轨迹优化

`TrajOptSolver::solve_cspace(start, goal)` 的真实循环：

```rust
let mut controls = self.linear_controls(&start_values, &goal_values);  // [1, C, 6]
let mut best = None;
for _ in 0..self.cfg.outer_iterations {                 // 2
    for budget in [self.cfg.initial_max_iters,           // 100
                   self.cfg.finetune_max_iters] {        // 25
        for _ in 0..budget {
            let positions = self.dense_positions(&controls)?;   // [1, T, 6]
            let metrics   = self.path_cost(&positions, None)?;  // 9 类代价聚合
            best = Some((positions, controls.clone(), metrics));
            if (cost - metrics.total).abs() <= cost_tolerance || !metrics.feasible {
                break;
            }
            cost = metrics.total;
            controls = self.relax_towards_goal(&controls, &goal_values);
        }
    }
}
if !metrics.feasible || metrics.collision_cost > 0.0 {
    return Ok(TrajOptResult::no_solution("…violates the configured collision margin"));
}
```

几个实现细节：

* `dense_positions` 用三次 B 样条把控制多边形 `[1, C, 6]` 求值成稠密轨迹
  `[1, T, 6]`，`C = trajectory_steps + 1 = 17`。
* `path_cost` 聚合的 9 类代价见 `RUST_ARCHITECTURE.md` §5.6；本场景起作用的是
  `cspace`（靠近目标）、`scene_collision`（离柱子和桌面）、`self_collision`。
* 终止条件里 `collision_cost > 0` 是**硬失败**，不是软罚。所以“代价看起来降了
  但仍有碰撞”不会返回成功。
* 成功时 `plan_for(&best_controls, max_dt)` 生成均匀 `dt`，
  `duration = (T - 1) × dt`。

### 6.5 尝试 1：图种子 + 分段精修

`graph_attempt` 先构造 `BoundsValidator`，再调 `find_path`：

```rust
let validator = BoundsValidator {
    kinematics: self.trajopt.kinematics(),
    scene: self.trajopt.scene(),
    lower: &self.lower,
    upper: &self.upper,
    joint_names: self.trajopt.joint_names(),
    enabled_links: &self.enabled_links,
    sphere_owners: &self.sphere_owners,
    steps: self.cfg.edge_validation_steps,     // 8
    margin: self.cfg.collision_margin,         // 0.01
};
let query = self.graph.find_path(&start_values, &goal_values, &validator)?;
```

* **图不近似碰撞**。`BoundsValidator` 用的扫掠校验与轨迹代价是同一套精确
  oracle；否则会出现“图认为能过、轨迹校验撞上”的假路径。这是刻意的设计约束。
* `HaltonSchedule(sampler_seed = 11)` 保证同一 `(seed, stream, index)` 下采样顺序
  完全可复现，失败可重放。
* 返回的 `waypoints` 是**构型节点序列**，不是轨迹。

随后 `refine_waypoints` 把相邻节点逐段交给 `solve_cspace`：

```rust
for pair in waypoints.windows(2) {
    let seg = self.trajopt.solve_cspace(&self.joint_state(&pair[0])?, &self.joint_state(&pair[1])?);
    // 拼接：第一段整段拷贝，后续段跳过重复接缝点（dof 个值）
}
```

拼接后构造 `[1, T, 6]`，写入预分配的 `ResultSlot`，状态置 `Success`，
`attempts = [Graph]`。最终 `plan_joint_goal` 把整次请求的 `attempts` 设成
`[Direct, Graph]`（按实际执行顺序）。

### 6.6 结果对象

```rust
pub fn success(&self) -> &[bool]          // [B]
pub fn any_success(&self) -> bool
pub fn positions(&self) -> &Tensor        // [B, T, D]
pub fn joint_names(&self) -> &[String]    // 与最后一维对应
pub fn status(&self) -> MotionPlannerStatus
pub fn cost(&self) -> f32
pub fn duration(&self) -> f32
pub fn attempts(&self) -> &[AttemptKind]
```

`plan_pose` 还有一层保护：如果 `plan_joint_goal` 返回 `Unreachable`，会用
`no_solution(Unreachable)` 重建结果并保留 attempts，避免把“端点无解”误报成
“路径失败”。

---

## 7. 阶段 4：消费结果

```rust
let result = planner.plan_pose(&goal, &start, 2)?;

match result.status() {
    MotionPlannerStatus::Success => {
        let shape = result.positions().shape();       // [1, T, 6]
        let steps = shape[1];
        let dof = shape[2];
        let data = result.positions().data();         // 行主序，长度 steps * dof

        for step in 0..steps {
            let q = &data[step * dof..(step + 1) * dof];
            // q 的顺序 = result.joint_names()，不是调用方传入的顺序
            command_arm(q);
        }
    }
    status => eprintln!("planning failed: {status:?}"),
}
```

消费侧的四条铁律：

1. **按 `joint_names()` 下发**。锁定关节也可能出现在张量里，必须显式挑选/重排。
2. **单问题要按 `valid_steps` 裁剪**。批处理结果里无效行是 padding。
3. **不要用求解器的 `solution` 直接当轨迹**。那是优化动作；可执行的是
   `positions()`。
4. **`duration()` 与 `dt` 一起看**。真正的采样间隔来自轨迹本身的 `dt`，
   不是 `knot_dt`。

---

## 8. 可运行版本

### 8.1 Rust：CLI 里的最小模板

仓库里已有一条**能直接跑**的等价链路（Franka fixture，数值不同、代码路径相同）：

```bash
cd rust
cargo run -p curobo-cli -- plan-pose \
  --robot franka \
  --artifact rust/fixtures/artifacts/franka
```

它对应的实现就是 §6 的完整路径：

```rust
// crates/curobo-cli/src/lib.rs::run_plan_pose（节选）
let model = load_model(bundle)?;
let kinematics = Kinematics::new(model.clone());
let values = default_joint_values(bundle)?;
let target = target_values(&model, &values, &[0.25, -0.2, 0.15, -0.1, 0.1, -0.05, 0.04]);
let goal = tool_goal(&kinematics, &target)?;      // 用 FK 造一个必然可达的目标
let start = joint_state(&model, &values)?;
let mut planner = MotionPlanner::new(kinematics, MotionPlannerConfig::default())?;
planner.warmup(&start, &goal, 1, true)?;
let result = planner.plan_pose(&goal, &start, 2)?;
println!("status: {:?}", result.status());
println!("success: {:?}", result.success());
println!("steps: {}", result.positions().shape()[1]);
println!("duration s: {}", result.duration());
```

当前 fixture 上的实际输出：

```
artifact: /…/rust/fixtures/artifacts/franka
robot: franka
backend: native-cpu
fixture artifact: true
status: Success
success: [true]
steps: 29
duration s: 1.4
```

`steps` 是 `[1, T, 6]` 里的 `T`，`duration` 是 `(T - 1) × dt`。

> 为什么示例用 FK 造目标而不是写死常量？为了**保证目标可达**，让示例的失败
> 只可能来自规划器，而不是来自一个碰巧够不到的魔法数字。

### 8.2 Python：控制页实际走的路径

PyO3 的 `Planner` 只绑定了 `plan_cspace`（`plan_pose` 未暴露），所以
`piper_control.py` 把两步拆开显式调用：

```python
# 1) 端点 IK：显式用当前关节角做种子
ik = robot.solve_ik(tool_frame, [*position, *quaternion], seed=list(start))
if not ik.success:
    return "IK 无解：目标可能被障碍物阻挡，或超出工作空间/姿态不可达"

# 2) 关节空间避障规划
plan = planner.plan_cspace(list(start), list(ik.positions))
if not plan.success:
    return f"规划失败：{plan.status}"

# 3) 扁平 List[float] → 逐行 [6]
rows = [plan.positions[i:i + 6] for i in range(0, len(plan.positions), 6)]
```

这与 §6 的 `plan_pose` 完全等价，只是把“端点 IK”这一步交回调用方，
好处是页面能分别显示 IK 误差和规划耗时：

```python
self.plan_ik = {"ok": ik.success, "position_error": ik.position_error,
                "rotation_error": ik.rotation_error, "ms": ik_ms}
self.plan_info = {"ok": plan.success, "status": plan.status,
                  "steps": len(rows), "ms": elapsed}
```

`PlannerSolution` 的字段：`success: bool`、`status: str`、
`positions: list[float]`（扁平 `[T*D]`）、`joint_names: list[str]`。

---

## 9. 失败矩阵

规划失败不是一个笼统的“出错”，而是几个可区分的状态：

| 现象 | 返回值 | 含义 | 处理 |
| --- | --- | --- | --- |
| 目标位姿 IK 全种子失败 | `status = Unreachable`，`success = [false]` | 目标不可达/姿态不可行/被障碍堵死 | 换目标、放宽姿态、加种子数 |
| 直接与图都失败 | `status = NoSolution` 或 `AttemptsExhausted` | 有端点解，但找不到无碰路径 | 提高 `max_attempts`、降低 `collision_margin`、检查场景 |
| 关节目标超限 | `TrajOptResult::no_solution` | goal 关节值在限位外 | 先裁剪/校验目标 |
| 场景容量不足 | `SceneError` | 障碍数超过 `SceneCapacity` | 构造时按最大场景分配 |
| 后端缺能力 | `CapabilityError::Missing { backend, capability }` | 请求的后端不支持某项能力 | 换后端；**不会**静默回退 |
| 配置非法 | `MotionPlannerError::InvalidConfig(field)` | 0 次尝试、非正分辨率等 | 构造期就报，不进热路径 |
| 用后继续调用 | `MotionPlannerError::Destroyed` | `destroy()` 之后又请求 | 生命周期 bug |

两条判断原则：

* **不可达是结果，不是异常**。`Unreachable` 走 `status()`，不走 `?`。
* **能力缺失是异常，不是降级**。缺 CUDA 就报 `CapabilityError`，绝不偷偷用 CPU。

还有一个实现细节值得单独提：`MotionPlannerConfig::outer_iterations` 目前只参与
`validate()`（必须非零），实际的两阶段重复次数来自
`TrajOptConfig::outer_iterations`。调参时应改 `cfg.trajopt.outer_iterations`。

---

## 10. 为什么这条路径能绕开柱子

把本例的关键决策按因果排一遍：

1. **TCP 是模型里的固定帧**，所以“夹爪中心到 0.30 m”这个目标在 IK 里就是
   一个精确的 6-DoF 位姿约束，不存在运行时偏移误差。
2. **IK 有多解**。同一个末端位姿对应多组关节角；碰撞感知阶段会选“整臂离柱子
   更远”的那组。这给了后续规划绕行空间。
3. **直接优化只看一条直线初值**。它没有全局信息，撞上柱子就只能失败——
   这是特性不是缺陷，直接分支本来就该快而局部。
4. **图搜索负责全局拓扑**。RRT 在构型空间里采样，能找到“先退再绕”的节点序列；
   它只保证节点与边无碰，不保证平滑。
5. **分段 TrajOpt 负责局部质量**。每个 RRT 边再解一次 `solve_cspace`，
   于是最终轨迹同时具备：全局绕行、关节限位、碰撞裕度、时间参数化。
6. **`stop_on_success = true`** 让第一次成功立即返回，不浪费后续尝试。

这也解释了调参顺序：先确认 IK 可达（`Unreachable` 与 `NoSolution` 要分清），
再调图的采样预算，最后才动 TrajOpt 的权重与迭代数。

---

## 11. 与控制页的对应

| 页面动作 | Rust/PyO3 调用 | 备注 |
| --- | --- | --- |
| 启动 | `Robot(yaml, assets)` → `Planner(robot, scene)` | 各构造一次 |
| 点击工作平面 | `robot.solve_ik(frame, pose7, seed=start)` | 页面单独显示 IK 误差 |
| 执行 | `planner.plan_cspace(start, ik.positions)` | `max_attempts` 用默认 2 |
| 拖动柱子 | 重建 `Scene` → `robot.update_scene` + `planner.update_scene` | 内部走 `update_world` + `reset_seed` |
| 再执行 | 同上 | 旧图节点已清空，不会走出已被占用的边 |

`update_world` 的实现就是两行，但语义很重要：

```rust
pub fn update_world(&mut self, scene: Scene) {
    self.trajopt.update_world(scene);
    self.reset_seed();          // 丢弃为旧障碍布局建立的图节点
}
```

忘记 `reset_seed` 的后果是：图里还留着穿过新障碍位置的旧节点，规划器可能
返回一条“曾经合法、现在穿模”的路径。

---

## 12. 排障清单

按顺序检查，能定位绝大多数失败：

1. **位姿约定**：`wxyz` 还是 `xyzw`？是否归一化？单位是米还是毫米？
2. **关节顺序**：`start.joint_names()` 是否等于 `planner.joint_names()`？
   结果下发前是否按 `result.joint_names()` 重排？
3. **起点合法性**：起点自身是否已碰撞/超限？把起点喂给 `collision` 命令先查一遍。
4. **可达性**：先用 `ik` 命令单独验证端点，区分 `Unreachable` 与 `NoSolution`。
5. **场景**：障碍位姿是否与规划器同一坐标系？容量是否够？移动后是否 `reset_seed`？
6. **裕度**：`collision_margin` 是否大于实际装配误差？机器人球体是否覆盖指尖？
7. **预算**：`max_attempts`、`graph_max_iterations`、`graph_max_nodes_per_tree`
   是否被压得太小？
8. **生命周期**：是否在请求循环里重新 `new`？`telemetry().constructed_solvers`
   是否仍为 1？

`telemetry()` 是最省事的一组证据：

```rust
let t = planner.telemetry();
assert_eq!(t.constructed_solvers, 1);   // 没有重复构造
assert!(t.reused_calls > 0);            // 确实在复用
println!("{:?}", t);                    // calls/attempts/direct/graph_paths/successes
```

---

## 13. 一页速记

```
artifact  → 校验索引/manifest/校验和
model     → 纯解析，joint_names 是权威顺序
kinematics→ 一次融合 pass 出全链接位姿 + 工具位姿 + 球心
scene     → 固定容量，查询期零分配
start/goal→ JointState [B,H,D] / GoalToolPose [B,H,L,G,·]，wxyz
planner   → 构造一次 → update_world → warmup → 复用
plan_pose → reorder → IK(两阶段) → Direct → Graph → 拼接 [B,T,D]
consume   → 按 joint_names 下发，按 valid_steps 裁剪
fail      → Unreachable 是结果，CapabilityError 是异常，绝不静默回退
```
