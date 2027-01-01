<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# cuRobo Rust 移植版 · 详细文档

本文是 [`rust/README.md`](README.md) 的展开版：README 回答“怎么跑”，本文回答
“为什么这样分层、每个 crate 负责什么、一次规划请求到底经过哪些函数、契约边界在哪里”。
逐函数的单次请求走读见 [`RUST_PLANNING_WALKTHROUGH.md`](RUST_PLANNING_WALKTHROUGH.md)。

读者对象是需要在 Rust 侧集成 cuRobo、排查规划失败、或评估移植完成度的人。
Python API 文档见仓库根的 `docs/`；C++ 运行时见 `cpp_runtime/`。

> 事实基准：本文的统计数字由当前工作区源码直接汇总（`crates/*/src`，
> 不含 `target/`）。行为描述以 `lib.rs` 的模块文档、公开签名和
> `crates/*/tests` 为准。若代码与本文冲突，以代码为准，并请修正本文。

---

## 0. 速览

| 项目 | 值 |
| --- | --- |
| 定位 | cuRobo 的纯 Rust 移植：运动学、碰撞、IK、轨迹优化、图搜索、MPC、感知建图 |
| 工作区成员 | 24 个 crate（`rust/Cargo.toml`） |
| 源码规模 | 315 个 `.rs` 文件，约 12.6 万行（含测试） |
| 测试函数 | 701 个 `#[test]`，分布在 93 个文件 |
| 集成测试 | 63 个 `crates/*/tests/*.rs` |
| 工具链 | Rust 1.95，edition 2024 |
| 许可 | Apache-2.0 |
| 数值约定 | `f32`、米、弧度、秒、`wxyz` 四元数 |
| GPU 抽象 | CubeCL 0.11.4（精确锁定），CPU 参考后端始终可用 |
| 语义基准 | `cpp_runtime/`（C++ 运行时）；Rust 侧不提供 C ABI |
| 验证等级 | Tier 1（解析夹具 + 自洽）通过；Tier 2（Python oracle / CUDA）在 G3 门禁下 blocked |

两种“完成度”必须分开看：

* **接口与算术完成度**：所有 crate 都有公开 API、类型化错误和单元/集成测试。
* **跨实现数值一致性**：只有 CPU 参考与 `cubecl-wgpu` 被实测；CUDA 与
  Python oracle 因本机无 CUDA 设备而**明确阻塞**，从不计为通过。

---

## 1. 快速开始

### 1.1 工具链

```bash
rustup show                 # 期望 1.95
cd rust
cargo build --workspace
cargo test --workspace
```

`rust/rust-toolchain.toml` 固定 `channel = "1.95"`，组件含 `clippy`、`rustfmt`。

### 1.2 CLI

所有命令都要求 `--artifact`，路径相对当前目录或仓库根解析；缺参数、未知机器人、
未知命令返回退出码 2，能力协商失败返回退出码 1 并打印类型化 `CapabilityError`。

```bash
cargo run -p curobo-cli -- fk              --robot franka --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli -- ik              --robot franka --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli -- collision       --robot franka --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli -- plan-pose       --robot franka --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli -- plan-waypoints  --robot franka --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli -- mpc             --robot franka --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli -- map             --robot franka --artifact rust/fixtures/artifacts/franka
```

### 1.3 示例二进制

`crates/curobo-cli/examples/` 下的 7 个示例是 CLI 函数的薄封装，输出语法与错误处理
完全一致，因此两者不会漂移：

```bash
cargo run -p curobo-cli --example fk            -- --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli --example ik            -- --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli --example collision     -- --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli --example plan_pose     -- --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli --example plan_waypoints -- --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli --example mpc           -- --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli --example mapping       -- --artifact rust/fixtures/artifacts/franka
```

### 1.4 后端选择

```bash
cargo run -p curobo-cli -- fk --backend cpu   ...   # 默认，原生参考实现
cargo run -p curobo-cli -- fk --backend wgpu  ...   # cubecl-wgpu：macOS Metal / Linux Vulkan
cargo run -p curobo-cli -- fk --backend metal ...   # cubecl-metal（Apple）
cargo run -p curobo-cli -- fk --backend cuda  ...   # 需 --features cuda，默认不编译
```

注意：示例的**数值路径**仍是 Rust CPU 实现；选择 `metal`/`wgpu` 验证的是后端契约
（能力、缓冲、派发），不是“换了一条 CUDA 计算路径”。

### 1.5 验证命令

```bash
cargo test --workspace                                             # 单元 + 集成
cargo run -p curobo-parity -- check --suite franka                 # 解析夹具一致性
cargo test -p curobo-differential --test differential -- --nocapture   # Rust ↔ C++ 差分
cargo clippy --workspace --all-targets -- -D warnings
cargo deny check licenses
cargo package --list --allow-dirty -p curobo-gpu
```

启用活体 C++ oracle（需要先构建 `cpp_runtime`）：

```bash
export CUROBO_DIFF_CPP_ORACLE="$PWD/../cpp_runtime/build/differential/curobo_differential_oracle"
export CUROBO_DIFF_CPP_ARTIFACT="$PWD/../cpp_runtime/robot/artifacts/franka"
cargo test -p curobo-differential --test differential -- --nocapture
```

### 1.6 Python 绑定（可选）

```bash
uv venv .venv-py && source .venv-py/bin/activate
maturin develop -m rust/crates/curobo-py/Cargo.toml
python -c "import curobo_py; print(curobo_py.version())"
```

默认工作区构建**不含**任何 Python 符号；`maturin` 通过
`crates/curobo-py/pyproject.toml` 的 `[tool.maturin]` 打开 `python` feature。
用 `cargo build -p curobo-py` 得到的是没有模块初始化器的动态库，`import curobo_py`
会失败——这是刻意设计，避免核心 crate 反向依赖 Python。

---

## 2. 设计原则

这些原则贯穿所有 crate，也是读代码时最省时间的“心智模型”。

| 原则 | 具体体现 | 典型位置 |
| --- | --- | --- |
| **显式失败** | 公开 API 不用 panic 表达失败；不可达目标是 `success = false`，不是 `Err`；能力缺失是 `CapabilityError` | `curobo-gpu/src/error.rs`、`curobo-solver/src/result.rs` |
| **零回退** | 请求的后端不可用就报错，绝不悄悄换成 CPU | `curobo-gpu/src/capability.rs` |
| **固定容量** | 场景、图、块池在构造期一次性分配，查询期不分配 | `SceneCapacity`、`BlockSparseStorage` |
| **构造一次、预热、复用** | 规划器/求解器不在请求循环里创建，也不按锁定关节值缓存 | `MotionPlanner` 模块文档 |
| **类型化错误** | 每个 crate 一个 `Error` 枚举，`thiserror` 实现，前缀化 `Display` | `*Error` |
| **边界校验** | 张量秩/维/名称在容器构造时检查，坏布局进不了求解器 | `curobo-types` |
| **纯解析** | 配置解析不求值 Python 表达式、不擅自补默认值 | `curobo-model` |
| **可复现** | Halton/采样器按 `(seed, stream, index)` 生成，种子可完全复现样本顺序 | `curobo-graph`、`curobo-optim` |
| **无全局状态** | 运行时开关作为显式值传递，日志由调用方持有 | `RuntimeFlags`、`Logger` |

---

## 3. 分层架构

### 3.1 六层结构

| 层 | crate | 职责 |
| --- | --- | --- |
| **L1 基础** | `curobo-core`、`curobo-types` | f32 数学（Vec3/Mat3/Quat/Se3）、运行时开关、日志、YAML 配置值、关节伺服；张量/关节状态/位姿/样条等共享值类型 |
| **L2 模型** | `curobo-model`、`curobo-kinematics`、`curobo-collision`、`curobo-trajectory` | YAML/URDF/XRDF 解析与关节排序；FK、几何雅可比、逆动力学；固定容量碰撞场景与球体拟合；三次 B 样条与时间律 |
| **L3 求解** | `curobo-optim`、`curobo-cost`、`curobo-solver`、`curobo-graph`、`curobo-rollout` | L-BFGS/CG/GD/LM/MPPI/ES；9 类代价项与代价管理器；IK/TrajOpt/MPC 编排；双向 RRT 与 PRM；rollout 预留 |
| **L4 门面** | `curobo-motion` | `MotionPlanner` / `BatchMotionPlanner`：尝试策略、图回退、世界更新、附着体、遥测 |
| **L5 应用** | `curobo-perception`、`curobo-calibration`、`curobo-retarget`、`curobo-viewer` | TSDF/ESDF 建图与位姿精修；手眼/位姿标定；人→机动作重定向；USDA 可视化数据契约 |
| **L6 平台与工具** | `curobo-gpu`、`curobo-kernels`、`curobo-io`、`curobo-cli`、`curobo-py`、`curobo-parity`、`curobo-differential`、`curobo-bench` | 设备契约与 CubeCL 适配；内核目录 + CPU 参考 oracle；Artifact 读写；CLI/示例；PyO3；解析夹具；差分矩阵；基准 |

### 3.2 依赖图

```mermaid
graph TD
  core[curobo-core]
  types[curobo-types] --> core
  model[curobo-model] --> core & types
  kin[curobo-kinematics] --> core & model & types
  col[curobo-collision] --> model & types
  cost[curobo-cost] --> types & kin & col & model
  traj[curobo-trajectory] --> types & kin
  optim[curobo-optim] --> types
  solver[curobo-solver] --> optim & cost & col & kin & traj & types & model & core
  graph[curobo-graph] --> types
  motion[curobo-motion] --> solver & graph & cost & col & kin & model & types
  gpu[curobo-gpu] -->|cubecl / cudarc| ext[(GPU)]
  kernels[curobo-kernels] --> gpu & traj & types
  per[curobo-perception] --> types & calib
  calib[curobo-calibration] --> types
  retarget[curobo-retarget] --> kin & types
  io[curobo-io] --> types
  viewer[curobo-viewer] --> types
  parity[curobo-parity]
  diff[curobo-differential] --> parity & col & kin & model & optim & types
  bench[curobo-bench] --> motion & solver & kernels & per & gpu & io
  cli[curobo-cli] --> motion & solver & col & kin & model & io & gpu & per & core & types
  py[curobo-py] --> motion & solver & col & kin & model & per & types
```

要点：

* `curobo-core` 与 `curobo-parity` 没有内部依赖，是最底层。
* `curobo-motion` 是**唯一**给用户组装“规划器”的入口；它同时依赖求解器、图与碰撞。
* `curobo-cli`、`curobo-py`、`curobo-bench` 是三个“组装者”，它们之间的 API 用法必须一致。
* `curobo-kernels` 只依赖 `gpu` + `trajectory` + `types`，不反向依赖求解器。

### 3.3 依赖边（逐 crate）

| crate | 内部依赖 |
| --- | --- |
| `curobo-core` | — |
| `curobo-types` | core |
| `curobo-model` | core, types |
| `curobo-kinematics` | core, model, types |
| `curobo-collision` | model, types |
| `curobo-cost` | types, kinematics, collision, model |
| `curobo-optim` | types |
| `curobo-trajectory` | types, kinematics |
| `curobo-solver` | collision, core, cost, kinematics, model, optim, trajectory, types |
| `curobo-graph` | types |
| `curobo-rollout` | kinematics, trajectory, types（仅占位） |
| `curobo-motion` | collision, cost, graph, kinematics, model, solver, types |
| `curobo-perception` | types, calibration |
| `curobo-calibration` | types |
| `curobo-retarget` | kinematics, types |
| `curobo-gpu` | 无内部依赖（cubecl-*、cudarc） |
| `curobo-kernels` | gpu, perception, trajectory, types |
| `curobo-io` | types |
| `curobo-viewer` | types |
| `curobo-parity` | 无内部依赖 |
| `curobo-differential` | collision, core, kinematics, model, optim, parity, types |
| `curobo-bench` | collision, core, gpu, io, kernels, kinematics, model, motion, perception, solver, types |
| `curobo-cli` | collision, core, gpu, io, kinematics, model, motion, perception, solver, types |
| `curobo-py` | collision, core, kinematics, model, motion, perception, solver, types |

---

## 4. 全局数据契约

### 4.1 数值与几何约定

| 量 | 约定 |
| --- | --- |
| 精度 | 全部 `f32`；测试中禁止 `float64` |
| 长度 | 米 |
| 角度 | 弧度 |
| 时间 | 秒 |
| 四元数 | `wxyz`，规范为 `w ≥ 0` |
| 旋转矩阵 | 行主序，必须是 proper rotation（否则 `MathError`） |
| 组合 | `a.compose(b) = matrix(a) * matrix(b)` |
| 碰撞距离 | 局部坐标系有符号距离，障碍物内部为负 |
| 雅可比 | 行 = 世界系线速度 `xyz` + 角速度 `xyz`，形状 `[B, H, T, 6, D]` |

### 4.2 张量布局

| 类型 | 形状 | 说明 |
| --- | --- | --- |
| `JointState` | `[B, H, D]` | 关节维在最后 |
| `ToolPose` | `[B, H, L, 3/4]` | `L` 为工具帧数，位置与四元数分开存放 |
| `GoalToolPose` | `[B, H, L, G, 3/4]` | 增加 goal-set 维 `G` |
| 样条控制点 | `[B, C, D]` | `C` 含边界支撑，`C-3` 个三次 span |
| 规划结果 | `[B, T, D]` | 单问题需自行裁剪 padding |

### 4.3 错误模型

每个 crate 导出自己的 `Error` 枚举，`Display` 带类别前缀（`artifact:`、`ik:`、
`planner:` 等），CLI 直接转发。关键语义：

* `IkError::UnknownToolFrame`：目标帧不是模型的工具帧。
* `MotionPlannerStatus::Unreachable`：端点 IK 失败，属于**结果**而非错误。
* `CapabilityError::Missing { backend, capability }`：设备缺能力，绝不回退。
* `GpuError::ForeignResource`：跨后端实例使用句柄。
* `OptimError::NoSolution`：所有种子都失败。

---

## 5. Crate 详解

### 5.1 `curobo-core` — 数学、运行时与伺服

* **职责**：f32 几何原语、运行时开关、日志、定时、YAML 配置值、定频关节目标伺服。
* **关键类型**：`Vec3`、`Mat3`（含 `ROTATION_TOLERANCE`）、`Quat`、`Se3`、
  `RuntimeFlags`、`RuntimeContext`、`Logger`、`ConfigValue`、`CudaEventTimer`、
  `JointTargetServo`、`MathError`。
* **要点**：非法几何（非有限分量、零长方向、非正交矩阵）直接 `MathError`，
  不产生 NaN。所有“进程级开关”都是显式值，不读写全局状态。
* **依赖**：无内部依赖。

### 5.2 `curobo-types` — 共享值类型

* **职责**：镜像 Python 数据类并保持张量布局。
* **关键类型**：`Tensor`、`JointState`、`RobotState`、`Pose`、`ToolPose`、
  `GoalToolPose`、`SplineTrajectory`、`UniformTiming`、`TimeOptTiming`、
  `DeviceCfg`/`Device`/`DType`。
* **构造函数**：`Tensor::new(&shape, data)`、`JointState::from_position(tensor, names)`、
  `GoalToolPose::from_poses(&[(name, Pose)], num_goalset)`。
* **要点**：构造即校验秩、维、名称数量与唯一性，错误类型是
  `ShapeError`/`NameError`/`TypeError`。旋转运算全部委托 `curobo-core`。

### 5.3 `curobo-model` — 机器人模型与配置

* **职责**：读取 7 个机器人配置（`curobo/content/configs/robot/*.yml|*.xrdf`）、
  任务配置（`ik/`、`trajopt/`、`mpc/`、`graph_planner/`、`metrics_base.yml`）、
  解析 URDF 链接树，产出 `KinematicsModel`。
* **关键类型**：`KinematicsModel`、`RobotCfg`、`TaskCfg`、`UrdfModel`、`XrdfCfg`、
  `JointLimit`、`LockedJoint`、`MimicJoint`、`Sphere`、`LinkNode`、`ConfigValue`。
* **建模辅助**：`RobotBuilder`、`LiveModel`、`RobotDebugger`、`DebugReport`
  （对应“从 URDF 生成配置并检查球体覆盖”的工作流）。
* **要点**：解析是纯的——不求值 Python 表达式，不擅自补默认值。锁定关节与
  mimic 关节在建模期折进树里，只有主动关节产生雅可比列。
* **依赖**：core, types。

### 5.4 `curobo-kinematics` — FK、雅可比、逆动力学

* **职责**：一次融合 pass 计算全链接变换、每个工具帧的几何雅可比、每个碰撞球
  的世界坐标；RNEA/CRBA 逆动力学与质量矩阵。
* **关键类型**：`Kinematics`、`KinematicsState`、`KinematicsWorkspace`、
  `Dynamics`、`LinkInertia`、`JointReduction`。
* **关键方法**：`Kinematics::new(model)`、`forward(&JointState)`、
  `forward_into(&mut state, &mut workspace, &JointState)`（零分配热路径）、
  `reduce_dof(...)`、`JointReduction::reconstruct(...)`。
* **要点**：`forward()` 方便但会分配；循环里应复用 `KinematicsState` +
  `KinematicsWorkspace`。`KinematicsState` 同时带全链接位姿与工具帧子集，
  因为碰撞球与附着体会引用非工具帧链接。
* **依赖**：core, model, types。

### 5.5 `curobo-collision` — 场景与球体碰撞

* **职责**：固定容量场景（cuboid / capsule / cylinder / sphere / ESDF 体素网格 /
  三角网格 + BVH），机器人自碰撞与机器人-场景碰撞，扫掠校验，球体拟合，附着体管理，
  多环境场景。
* **关键类型**：`Scene`、`SceneCapacity`、`MultiEnvScene`、`Cuboid`、`Capsule`、
  `Cylinder`、`Sphere`、`VoxelGrid`、`TriangleMesh`、`MeshObstacle`、`SelfCollision`、
  `SceneCollision`、`SweptCollision`、`AttachmentManager`、`ObstacleHandle`、
  `ClusterSphereFitter`、`ClusterSphereFitConfig`、`ClusterFitResult`、
  `ClusterMeshFitConfig`、`ClusterMeshFitResult`。
* **关键方法**：`Scene::new(SceneCapacity)`、`add_cuboid(Cuboid)`、
  `add_sphere(Sphere)`、`Scene::swept_sphere_outside(...)`、
  `fit_spheres_to_mesh(...)`、`cluster_fit_mesh(...)`、`morphit_sphere_fit(...)`、
  `compute_sphere_fit_metrics(...)`、`Scene::voxel_bounds(handle)`、
  `Scene::update_voxel_cells(handle, coords, values)`、
  `Scene::find_by_name(kind, name)`、`Scene::validate_obstacle_pose(name, pose)`。
* **要点**：查询不分配；默认容量就是部署契约的 `{cuboid: 8, mesh: 2}`；
  `swept_sphere_outside` 是保守上界，用于跳过昂贵的精确查询。
  `VoxelGrid.dimensions` 是**体素个数**，`bounds()` 才给出米制有向包围；
  `update_voxel_cells` 用零基唯一 `(x, y, z)` 索引原地写 ESDF，重复或越界是类型化错误；
  `find_by_name` 与 Python 的 `names` 一样与 enable 掩码无关；
  障碍物位姿的四元数范数 ≤ `1e-6` 在原始 7 值入口（`validate_obstacle_pose`）被拒。
* **依赖**：model, types, nalgebra。

### 5.6 `curobo-cost` — 代价项与代价管理器

* **职责**：逐个镜像 `curobo/_src/cost/` 的 Warp 内核算术，输出
  `[batch, horizon]` 的逐状态值及其解析导数。
* **9 类代价**（`CostType`）：`cspace`、`tool_pose`、`scene_collision`、
  `self_collision`、`tool_velocity_limit`、`support_polygon`、
  `tool_relative_transform`、`start_cspace_dist`、`target_cspace_dist`。
* **关键类型**：`CostTerm`、`CostComponent`、`CostManager`、`CostInputs`、
  `CostGoals`、`CostRegistration`、`RobotCostManagerCfg`、`Bounds`、`JointLimits`。
* **要点**：只有 `self_collision` 的有效权重会被 transition model 的
  `interpolation_steps` 缩放，其余有效权重等于配置值。`CostManager` 聚合时
  不会串行混合 batch 行。
* **依赖**：types, kinematics, collision, model。

### 5.7 `curobo-optim` — 优化器

* **梯度类**：`Lbfgs`（两循环 / 无向量递推 / 紧凑 R 因子）、`ConjugateGradient`
  （Fletcher-Reeves / Polak-Ribiere / Dai-Yuan）、`GradientDescent`、
  `LevenbergMarquardt`（阻尼 `JtJ` + 信赖域比率 + 重试预算）。
* **线搜索**：`LineSearch` trait、`LineSearchStrategy`（greedy、Armijo、Wolfe、
  strong Wolfe 及两种近似形式）、`BacktrackingTestDouble`（golden 用确定性替身）。
* **采样类**：`Mppi`、`EvolutionStrategies`（共享分布/分区/squash/评估循环，
  仅均值协方差更新不同）、`GaussianSampler`（按 `(seed, stream, index)` 复现）。
* **编排**：`SeedManager`、`BestTracker`、`ActionBounds`、`GoalManager`、
  `MultiStageOptimizer`、`SolveBudget`/`StageBudget`。
* **适配器**：`TorchOpt`（Adam/AdamW/SGD/RMSprop/Adagrad/Adamax/Adadelta/Rprop/LBFGS）、
  `ScipyOpt`（已实现的 `minimize` 方法；未实现名单见
  `BLOCKED_SCIPY_METHODS` / `BLOCKED_TORCH_OPTIMIZERS`）。
* **依赖**：types, nalgebra。

### 5.8 `curobo-trajectory` — 三次 B 样条与时间最优

* **几何**：`SplinePath`（借用控制多边形、逐样本零分配）、`cubic_basis`、
  `complete_cubic_controls`、`SplineLayout`。
* **时间律**：`UniformTiming`（每 span 固定秒数）、`TimeOptTiming`（钳制三次
  平方速度曲线 + 积分时间表）、`TimingBasis`（正/反查表）。
* **重定时**：`TimeOptSolver` —— 在 `TimeOptTables` 上采样，用
  `curobo_kinematics::Dynamics` 构造精确线性行，解严格凸的原始-对偶内点问题，
  返回状态、力矩与积分时间表；对速度/加速度/力矩/加加速度四族约束做全局校验，
  不满足则整体放慢，仍不可行则 `TrajectoryError`。
* **执行**：`interpolate_into`（位置/速度/加速度/加加速度，写入调用方缓冲）、
  `TrajectoryExecutionManager`（逐条命令索引，不分配、不同步设备）、
  `SeedFitter`（稠密图路径 → 动作结 + 所需时间步）、`resample_by_arc_length`。
* **依赖**：types, kinematics。

### 5.9 `curobo-solver` — IK / TrajOpt / MPC 编排

* **`IkSolver`**：一次调用解 `B` 个工具位姿问题、每个 `G` 个 goal set、评估 `S` 个种子、
  返回每问题 `K` 个最优解。
  1. 种子来自 `SeedManager` 的确定性窗口序列（可前置调用方种子或当前状态）；
  2. 位姿-only 的 Levenberg-Marquardt 阶段（对应 `seed_ik/seed_ik_solver.py`）
     精修每个种子：工具位姿、每链接最近 goal set、关节限位罚；
  3. `exit_early` 满足则直接返回；否则进入 L-BFGS 阶段
     （`ik/lbfgs_ik.yml`），加入场景/自碰撞代价；
  4. 结果按位姿误差 + 相对当前配置距离排序，带每链接 selected goal-set、
     `optimized_seeds` 与 `SeedWindow`。
* **关键方法**：`IkSolver::new(kinematics, cfg)`、`solve_pose(&GoalToolPose,
  current_state, seed_config, return_seeds)`、`full_joint_solution(&IkResult)`、
  `update_world(Scene)`、`reset_seed()`。
* **`TrajOpt`**：`TrajOptConfig`（`initial_max_iters`、`finetune_max_iters`、
  `outer_iterations`、`trajectory_steps`、`knot_dt`、`max_dt`、`cspace_weight`、
  `pose_weight`、`collision_weight`、`collision_margin`、`cost_tolerance`）。
* **`MpcController`**：`MpcConfig`（`horizon`、`iterations`、`dt`、
  `candidate_dts`、`goal_weight`、`velocity_weight`、`acceleration_weight`、
  `cost_limit`）；`cold_start_solve` / `warm_start_solve` /
  `optimize_action_sequence`，结果给出候选耗时排名、接受候选、动作序列与尾部。
* **依赖**：optim, cost, collision, kinematics, trajectory, model, core, types。

### 5.10 `curobo-graph` — 确定性图搜索

* **职责**：有界双向 RRT 与 PRM，为规划器生成种子。**从不近似碰撞**：
  调用方提供的 `EdgeValidator` 必须来自与轨迹校验同一套精确扫掠 oracle。
* **关键类型**：`BidirectionalRrt`、`PrmPlanner`、`GraphPlannerConfig`、
  `GraphPath`、`PathResult`、`BatchedGraphResult`、`HaltonSchedule`、
  `EdgeValidator`、`validate_path`。
* **配置要点**：`cspace_resolution`、`fixed_steer_steps`、
  `max_nodes_per_tree`、`similarity_threshold`、`sampler_seed`；
  `MotionPlanner` 会从自身 `MotionPlannerConfig` 派生这些值。
* **依赖**：types。

### 5.11 `curobo-rollout` — 预留占位

当前**没有公开 API**，只是为后续 rollout/约束检查预留的 crate。读代码时不要
期待行为；rollout 相关能力目前分散在 `curobo-cost`（代价与其解析导数）和
`curobo-optim::Rollout`（采样器使用的代价与动作布局）里。

### 5.12 `curobo-motion` — 规划门面

* **`MotionPlanner`**：一个问题的单一构造点。持有一个轨迹优化器，优化器持有
  规划器使用的**唯一** IK 求解器——不要在同一模型上再建第二个 IK。
* **关键方法**：
  * `MotionPlanner::new(kinematics, MotionPlannerConfig)`
  * `warmup(&start, &goal, iterations, enable_graph)`：预热直接与图分支
  * `plan_pose(&GoalToolPose, &start, max_attempts)`
  * `plan_cspace(&start, &goal, max_attempts)`
  * `plan_pose_waypoints(&[GoalToolPose], &start, max_attempts)`
  * `plan_grasp(&start, &approach, &grasp, max_attempts)` = 两点 waypoint
  * `update_world(Scene)`、`reset_seed()`、`reset_cuda_graph()`
  * `enable_link_collision(link, bool)`、`link_collision_enabled(link)`
  * `update_link_inertial(...)`、`update_links_inertials(...)`、`link_inertial(link)`
  * `update_tool_criteria(...)`、`telemetry()`、`destroy()`、`is_destroyed()`
* **尝试策略**：`max_attempts`（默认 2）、`graph_attempt_after`（默认 1，即第 2 次
  尝试开启图种子）、`outer_iterations`、`stop_on_success`，
  图参数 `graph_samples_per_iteration`、`graph_max_iterations`、
  `graph_max_nodes_per_tree`、`graph_cspace_resolution`、`graph_fixed_steer_steps`、
  `graph_sampler_seed`、`edge_validation_steps`，以及 `collision_margin`、
  `return_seeds`。
* **`BatchMotionPlanner`**：每个固定容量槽位一个完全隔离的 `MotionPlanner`，
  全部在构造期建好；`BatchPlanResult` / `BatchProblemOutcome` 逐问题报告成功。
* **遥测**：`PlannerTelemetry` 记录 calls/attempts/direct/graph/graph_paths/
  successes/failures/constructed_solvers/reused_calls，用来证明“构造一次”没有被破坏。
* **依赖**：solver, graph, cost, collision, kinematics, model, types。

### 5.13 `curobo-perception` — 深度过滤与建图

* **流水线阶段**：`DepthFilter` → `RobotSegmenter` → `BlockSparseStorage`
  （TSDF）→ `integrator_tsdf`/`integrator_esdf`（相机 / LiDAR）→
  `extractor_voxels` / `extractor_mesh`（marching cubes）→
  `filter_semantic` → `raycast_tsdf` + `refiner_pose` →
  `renderer_tsdf` / `project_texture` → `detector_pose` / `refiner_pose` →
  `geometry_object`（刚体 / 铰接体）。
* **生命周期**：`Mapper` + `MapperConfig` + `MapperCapacity` + `FrameStats`，
  支持 block checkpoint 导入导出（`CHECKPOINT_FORMAT` / `CHECKPOINT_VERSION`）。
* **要点**：消费调用方数组、返回复用缓冲视图；每通道一个预分配块池，
  块分配/回收/衰减期间帧内零分配。全部 f32、米、行主序图像、`wxyz`。
* **依赖**：types, calibration。

### 5.14 `curobo-calibration` — 位姿标定

* **职责**：工具帧与传感器的手眼/位姿标定，提供共享的 f32 精修原语。
* **关键类型**：`PoseCalibrator`、`Pose`、`TriangleMesh`、`refinement` 模块原语。
* **依赖**：types, nalgebra, approx。

### 5.15 `curobo-retarget` — 动作重定向

* **职责**：对应 `curobo/motion_retargeter.py`：时间优先的工具位姿序列
  `SequenceGoalToolPose`，`MotionRetargeter::solve_sequence` 返回
  `RetargetResult`，关节位置堆叠为 `[num_envs, num_frames, num_dof]`。
* **依赖**：kinematics, types, nalgebra。

### 5.16 `curobo-gpu` — 设备契约

* **`Backend`**：拥有全部设备资源（buffer、stream、已注册 kernel）。句柄跨实例
  使用 → `GpuError::ForeignResource`。buffer 容量在分配时确定，`resize` 只能在
  容量内重解释布局，绝不增长。
* **`BackendKind`**（5 个）：`NativeCpu`、`CubeClWgpu`、`CubeClMetal`、
  `CubeClCuda`（需 `cuda` feature）、`CubeClCpu`（仅一致性测试）。
  生产偏好顺序：CUDA → wgpu → metal → native CPU。
* **`BackendRole`**：`Production` / `Conformance`；`select_backend` 在
  `BackendPolicy::Production` 下永不返回 `CubeClCpu`。
* **`Capability`**（10 个）：`KernelLaunch`、`HostTransfer`、`DispatchGraph`、
  `HardwareGraphCapture`、`F32AtomicAdd`、`F32AtomicMinMax`、`F16Storage`、
  `SharedMemory`、`WarpShuffle`、`CudaGraphConditionalNode`。
* **图捕获**：`DispatchGraph` 可记录固定形状求解循环；硬件捕获只存在于 CUDA/HIP，
  Metal 与 CPU 返回 `CapabilityError`；形状或调度变化 = 重新捕获，数据相关控制流
  留在主机循环。
* **探测**：`probe_portable_adapters()` 报告各路线实际声明的 limits、atomics、
  f16、subgroup、workgroup storage、storage buffer 数——按宿主协商，而不是查表。
* **要点**：公开面**不出现任何 CubeCL 类型**；CubeCL 适配器在契约背后。

### 5.17 `curobo-kernels` — 内核目录与参考 oracle

* **29 个 `CoreKernel`**：12 个 FK/雅可比/球体/空间代数/自碰撞/位姿代价/关节界/
  点积/L-BFGS 两循环/IK 结果误差、6 个 trajectory、11 个 mapper（哈希探测/分配、
  TSDF/LiDAR 积分、ESDF 初始化/JFA/解析/平滑轴、压缩提取、marching cubes、raycast）。
* **双实现**：每个内核一份 CubeCL 源 + 一份 `reference` 主机实现；
  `CpuBackend` 通过 `run_reference` 执行参考实现，一致性套件拿设备结果对比它。
* **公开面**：`Fixture`/`CoreShape`/`KernelSpec`、`run_reference`、`time_reference`、
  `client_for` + `KernelClient`、`TrajectoryPlan`、`capability_matrix`、类型化错误。
  不暴露 CubeCL 类型。
* **逃逸舱**：`ESCAPE_HATCH.md` 记录——没有内核需要逃逸，全部是可移植 CubeCL，
  没有手写 WGSL/MSL，也没有直接 CUDA 内核。

### 5.18 `curobo-io` — Artifact 序列化

* **`ArtifactBundle::open(root)`**：解析 `artifact_fixture.json` 索引，校验索引、
  8 份 manifest 的 schema 版本/维度/SHA-256，再按大小与校验和加载原始张量。
* **`ArtifactBundle::export(...)`**：以同一 schema 写回并重算校验和，无需 Python。
* **8 份 manifest 与 schema 版本**：

  | manifest | 文件键 | schema |
  | --- | --- | --- |
  | kinematics | `kinematics` | 1 |
  | ik | `ik` | 20 |
  | rollout | `rollout` | 1 |
  | trajopt | `trajopt` | 25 |
  | rrt | `rrt` | 9 |
  | motion | `motion` | 10 |
  | mpc | `mpc` | 2 |
  | mapper | `mapper` | 2 |

* **fixture vs 部署**：`kind = "fixture"` 的内核条目没有设备代码，
  `KernelMetadata::cubin` 只是可选元数据；fixture 绝不能当部署 artifact。
* **依赖**：types, serde, safetensors, sha2。

### 5.19 `curobo-viewer` — 可视化数据契约

* **职责**：构造场景/机器人/球体/轨迹的视图数据并序列化为 USDA；
  不依赖 Python、C++ 或交互式可视化适配器。
* **关键类型**：`ViewerSceneBuilder`、`ViewerScene`、`SceneObject`、`RobotLink`、
  `ViewerSphere`、`TrajectoryFrame`、`UsdWriter`、`parse_usda`。
* **注意**：这是**数据与 USDA 契约**，不是 `viser` 的逐字节替代；示例不启动交互式查看器。

### 5.20 `curobo-parity` — 解析夹具一致性

* **判据**：`abs(actual - expected) <= multiplier * (atol + rtol * abs(expected))`；
  后端乘数来自 manifest（CPU/CUDA 1x，可移植后端 2x）；任一侧 NaN/Inf 视为不匹配，
  整数张量精确比较。
* **关键类型**：`GoldenSet::open(dir)`、`check_against(suite, backend, actuals)`、
  `FixtureActuals`、`Selection`、`TensorSet`。
* **纪律**：manifest 记为 blocked 的 Python oracle 套件（`ik`、`mapper`、
  `motion_planning`、`rrt`、`trajopt`）始终被点名，不计为通过；crate 不写夹具目录。

### 5.21 `curobo-differential` — Rust ↔ C++ 差分矩阵

* **矩阵**：`cases/matrix.json`，**60 个 case**，由
  `rust/tools/make_differential_matrix.py` 生成，`--check` 校验未漂移。
* **三种 oracle**：
  * `golden`：Rust 重算 + `curobo-parity` 对比解析夹具（CPU 主机可跑）。
  * `native_cpp`：与 C++ 运行时 oracle 对比；oracle/artifact 缺失或运行时报错时
    标记 `blocked` 并给出原因，**从不计为通过**。
  * `delegated`：登记由哪个 Rust 集成测试覆盖，检查其存在性并报告为 delegated。
* **输出**：默认 `rust/target/differential-report.json`，可用 `CUROBO_DIFF_REPORT` 覆盖。

### 5.22 `curobo-bench` — 基准

* **模块**：`adapters`、`config`、`corpus` / `corpus_fetch`、`portable`、`runner`、`report`。
* **用途**：记录各后端/各任务的可复现基准；无硬件的门禁（CUDA / Metal-first 基线）
  写 blocked 证据，不伪造数字。

### 5.23 `curobo-cli` — CLI 与示例的共享实现

* **关键函数**：`parse_args`、`parse_backend`、`resolve_artifact_path`、
  `select_capable_backend`、`open_artifact`、`run_fk`/`run_ik`/`run_collision`/
  `run_plan_pose`/`run_plan_waypoints`/`run_mpc`/`run_map`。
* **校验链**：`open_artifact` → `select_capable_backend`（能力协商）→
  `load_model`（对比 artifact 关节顺序与本地 Franka 模型）→ 任务函数。
* **依赖**：几乎所有 L2–L5 crate。

### 5.24 `curobo-py` — PyO3 绑定

* **模块**：`curobo_py`，导出 `Robot`、`Scene`、`Planner`、`PlannerSolution`、
  `IkSolution`、`Mapper`、`version()`。
* **API 表**：

  | Python | 签名 | 说明 |
  | --- | --- | --- |
  | `Robot(robot_yaml, assets_root)` | 构造 | 载入模型并建立内部 `IkSolver` |
  | `robot.joint_names` / `tool_frames` | 属性 | 关节顺序、工具帧 |
  | `robot.forward(positions)` | `list[float] -> dict[str, list[float]]` | 工具帧位姿 |
  | `robot.solve_ik(frame, pose7, seed=None)` | `-> IkSolution` | 位姿为 `xyz + wxyz` |
  | `robot.update_scene(scene)` | | 替换 IK 的碰撞场景 |
  | `Scene()` / `add_cuboid(name, pose7, dims)` / `add_sphere(...)` / `len()` | | 障碍物集合 |
  | `Planner(robot, scene=None)` / `update_scene(scene)` | | 复用一个 `MotionPlanner` |
  | `planner.plan_cspace(start, goal)` | `-> PlannerSolution` | `positions` + `joint_names` |
  | `Mapper` | | 建图入口 |

* **要点**：`Planner` 复用同一 `MotionPlanner`，不要在请求循环里构造。绑定层只做
  GIL 侧的值转换与有限性校验，不做算法。

---

## 6. 端到端执行链

### 6.1 通用装配顺序

```rust
use std::path::Path;

use curobo_io::ArtifactBundle;
use curobo_model::KinematicsModel;
use curobo_kinematics::Kinematics;
use curobo_motion::{MotionPlanner, MotionPlannerConfig};
use curobo_types::{GoalToolPose, JointState, Pose, Tensor};

// 1) 打开并校验 artifact（索引、manifest、校验和）
let bundle = ArtifactBundle::open("rust/fixtures/artifacts/franka")?;

// 2) 建模：本地 YAML + 资产根；解析是纯的
let model = KinematicsModel::from_robot_file(
    "curobo/content/configs/robot/franka.yml",
    "curobo/content/assets",
)?;

// 3) 运动学实例
let kinematics = Kinematics::new(model.clone());

// 4) 起点：从模型关节顺序构造，避免顺序错位
let start = JointState::from_position(
    Tensor::new(&[1, 1, model.dof()], vec![0.0; model.dof()])?,
    Some(model.joint_names().to_vec()),
)?;

// 5) 目标：工具帧位姿（xyz + wxyz），批量/时间维在容器里补齐
let pose = Pose::new(
    Tensor::new(&[1, 1, 1, 3], vec![0.40, 0.0, 0.40])?,
    Tensor::new(&[1, 1, 1, 4], vec![1.0, 0.0, 0.0, 0.0])?,
)?;
let goal = GoalToolPose::from_poses(&[("panda_hand".to_owned(), pose)], 1)?;

// 6) 规划器只构造一次
let mut planner = MotionPlanner::new(kinematics, MotionPlannerConfig::default())?;
planner.warmup(&start, &goal, 1, true)?;

// 7) 热路径：每次只换起点/目标
let result = planner.plan_pose(&goal, &start, 2)?;
assert!(result.any_success());
let trajectory = result.positions();          // [B, T, D]，单问题需裁剪
let names = result.joint_names();             // 读取顺序，不要假设
```

### 6.2 `fk`：artifact → 模型 → FK

`run_fk` 依次：校验 artifact 与后端 → 载入模型并对齐关节顺序 → `Kinematics::new`
→ `forward` → 打印关节顺序、基座帧、默认工具位姿。对应公开面：
`ArtifactBundle`、`KinematicsModel`、`Kinematics::forward`。

### 6.3 `ik`

`run_ik` 先用 FK 生成一个**必然可达**的目标（避免用魔法常量），再
`IkSolver::solve_pose`，打印逐行 `success`、位置/旋转误差与种子上限。对应公开面：
`IkSolver`、`GoalToolPose`、`IkResult`。

### 6.4 `collision`

`run_collision` 构造 `Scene::new(SceneCapacity)` + 一个 `Cuboid`，把机器人球体
写入世界并做 `SceneCollision` 查询，输出世界系球心张量。对应公开面：
`Scene`、`Cuboid`、`SceneCollision`。

### 6.5 `plan-pose`

真实代码（`run_plan_pose`）就是最小可复制的模板：

```rust
let kinematics = Kinematics::new(model.clone());
let goal = tool_goal(&kinematics, &target_values)?;
let start = joint_state(&model, &values)?;
let mut planner = MotionPlanner::new(kinematics, MotionPlannerConfig::default())?;
planner.warmup(&start, &goal, 1, true)?;
let result = planner.plan_pose(&goal, &start, 2)?;
```

注意 `warmup` 会把直接分支与图分支都走一遍；首次调用的 JIT/图捕获开销不计入稳态延迟。

### 6.6 `plan-waypoints`

`plan_pose_waypoints` 内部逐段 `plan_pose`，把段结果拼成一条统一轨迹；
任一段无解即返回 `no_solution` 并携带已完成段的 attempts。GPU 图捕获路径下
waypoint 仍是主机循环（见 §17）。

### 6.7 `mpc`

`MpcController::setup(kinematics, MpcConfig)` → `update_goal_tool_poses` /
`update_current_state` → `cold_start_solve`（首帧）/ `warm_start_solve`（后续）→
读取 `next_action`、`action_sequence`、`tail`、候选耗时排名与 `status`。

### 6.8 `map`

`Mapper` 接收内存中的合成深度图与相机观测，执行 TSDF 积分 → ESDF → 表面体素 →
网格，输出统计与可导出的 checkpoint。示例不接真实相机。

---

## 7. 运动规划栈深入

### 7.1 IK 两阶段

```
种子窗口 (SeedManager)
   │  可选：调用方种子 / 当前状态前置
   ▼
[阶段 1] 位姿-only Levenberg-Marquardt
   │  残差：工具位姿 + 每链接最近 goal set + 关节限位罚
   ├─ exit_early 满足 → 直接返回
   ▼
[阶段 2] L-BFGS
   │  代价：位姿 + 场景碰撞 + 自碰撞
   ▼
排序：位姿误差 ↑、距当前配置 ↓ → 每问题返回 K 行
```

设计含义：

* `return_seeds` 必须 ≥ 1；返回的是**每问题 K 行**，不是全局一条。
* 不可达 = `success: false`。调用方不该用 `?` 把“规划不出”当异常处理。
* `optimized_seeds` 与 `SeedWindow` 暴露出来，便于调参和复现。

### 7.2 轨迹优化

`TrajOptConfig` 的 `initial_max_iters + finetune_max_iters` 合成一次有界求解的迭代预算；
`outer_iterations` 每次从**清空的曲率历史**重启并延续同一个 iterate（没有粗/细两个阶段）。
`cost_tolerance` 是相对 ftol（`≤ tol · max(|prev|, 1)`），不是绝对改进量。
`trajectory_steps` 决定完整控制多边形的点数（`K = trajectory_steps + 1`），
`knot_dt`/`max_dt` 决定稠密采样与时间刻度；两者都在 `TrajOptConfig::validate()` 里、
任何分配之前被检查（`max_dt >= 1e-4` 且推得样本数不超过 `MAX_TRAJECTORY_STEPS`）。

当前接线 **5 组代价**：c-space 位置边界、终端 c-space 目标
（`cspace_target_weight`，默认 1.0，补齐关节目标吸引）、scene collision、
self collision（`self_collision_weight`，默认 1e4，经
`RobotCostManagerCfg::build` 注册，无球模型自动跳过）、终端 tool pose。
`TrajOptConfig::cspace_state`（默认 false）可选接上五维 STATE 项（上游权重
`[1e4,1e4,1e2,50,1e2]`、activation 0.01、l2 `[1e3,1e4,5,0,1e4]`），并带
velocity/acceleration/jerk 行的解析伴随（`accumulate_control_gradient` 用
`B0 + B1/knot_dt + B2/knot_dt² + B3/knot_dt³`）。l2 不再用固定常数，而是按 knot
间隔推导：`w_eff[n] = w_upstream[n] · knot_dt^(2n)`（velocity n=1、acceleration n=2、
jerk n=3；`state_l2_weights`）。默认仍是 false：用该推导尺度后，Franka 终端关节
golden（1.1e-3 rad ≤ 0.05）与自碰撞修复（种子 200.5 → 0，18 次迭代）都通过，但 4b
的 cuboid 绕障在 117 次迭代后停在 2.42 的场景碰撞代价，未达到 position-only 的精确 0。
因此 STATE 保持 opt-in，position-only 仍是默认且语义未变。`retime`
（默认 true）已经接上：`solve_cspace`/`solve_pose` 的结果改用 `TimeOptTiming`，`duration`
等于时间表末节点，稠密采样仍受 `max_dt` 约束；TimeOpt 拒绝路径时返回
`TrajOptError::TimeOpt`，不回退。热路径 `solve_cspace_values` 保持 uniform（TimeOpt
每次请求会分配，零分配门禁不允许）。

#### 7.2.1 优化器结构与上游差异

上游 `plan_cspace`（`curobo/_src/motion/motion_planner.py:1166`）是 GPU 生产流水线：
`num_seeds` 批量种子 → 线性/graph 种子拟合 → 可选的 metrics rollout 种子评估（通过
即直通）→ `TrajOptSolver.solve_cspace`（`num_iters = 50`、`inner_iters = 25`、
approx-Wolfe 三尺度线搜索、history 26，见
`curobo/content/configs/task/trajopt/lbfgs_bspline_trajopt.yml`）→ B-spline 控制点 +
retiming → 结果标量与插值计划回读主机。代价与约束是五组：scene collision
（`use_sweep` + `use_speed_metric`，权重 1e5）、self collision（1e4）、c-space 五维权重
`[1e4, 1e4, 100, 50, 100]` 速度/加速度/jerk/能量正则、tool pose（1e6/1e5）。

本端口现在是**梯度型优化器**（不再是 2026-12 之前的启发式松弛）：

* 种子：`linear_controls` 生成完整控制多边形，第 `0` 与 `K-1` 行固定为 start/goal。
* 自由变量：内部行展平 `(K-2)·D`。`TrajectoryObjective` / `SolverObjective` 用
  `evaluate_objective` 前向（同一个 `InterpolatePlan` 稠密采样 + cspace/scene/tool-pose）
  与解析伴随，经 `cubic_basis` 位置行与 `span_coordinate` 转置回控制点；中心差分 golden
  最差分量 7.9e-4，容差 `5e-3 + 5e-3·|fd|`。
* 优化器：`curobo_optim::LbfgsB`（投影梯度 + 逐关节 box bounds + 复用 `LbfgsHistory`
  与 Armijo 工作区）。`TrajOptSolver` 在构造期持有工作区，热路径零分配
  （1000 次 `plan_pose` 调用分配数 = 0 的断言仍在）。任何错误路径都会归还原状态，
  失败以 `NoSolutionFailure::OptimizerExhausted { iterations, detail }` 或 typed
  `TrajOptError` 上报，不会把求解器留在不可用状态。
* 自碰撞：`RobotCostManagerCfg::build` 注册 `SelfCollisionCost`（`self_collision_weight`
  默认 1e4，activation 沿用上游默认 0.0）；无球模型注册为 disabled，求解器不持有该项。
  评估逐稠密样本进行，球心 cotangent 与 scene 用同一条 `chain_spheres` 链回传到关节。
* 端点语义：固定的只是**控制多边形**的两行。完整三次基在 `u=1` 处取
  `[0, 1/6, 4/6, 1/6]`，稠密末样本是 `1/6·c[K-3] + 4/6·c[K-2] + 1/6·c[K-1]`，因此路径
  末端比目标少约一个 knot 步长——实测偏差 ~1e-5 rad，由 `trajopt_golden` 记录并断言。
  关节目标吸引逐样本只加在终端稠密样本上（否则会把整条路径压向目标）。
* 多工具坐标系：`TrajOptSolver::goal_tool_pose` 对整个 `[1, 1, links, *]` 布局逐帧构造，
  不再只取 frame 0。

仍与上游不同的部分及原因：

| 层 | 事实 | 后果 |
| --- | --- | --- |
| **端口定位** | CPU 参考 + 语义/接口 parity；GPU 数值 parity 由门禁 G3 标记 blocked | Python 为固定形状 CUDA graph 与发射摊薄而设计的批量种子、`inner_iters` 块、metrics rollout 不照搬——CPU 上只会变成 N 倍串行 |
| **成本覆盖** | 5 组代价（边界 / 终端目标 / 场景 / 自碰撞 / tool pose）；五维 STATE 项已接线但默认关闭（`cspace_state`，l2 按 `knot_dt^(2n)` 推导） | effort/energy 两个分量仍未接（稠密 pass 无 torque）；STATE 默认关闭的唯一原因是 4b 绕障 fixture 在 STATE 下停在 2.42 残余场景碰撞（见 §7.2） |
| **种子** | `num_seeds`（默认 1）已接线：lane 0 是线性多边形，其余为闭式抛物线鼓包（幅度 0.25·⌈s/2⌉ 的 start→goal 增量，奇正偶负，无 RNG），逐 lane 复用同一 `LbfgsB` 工作区，按最终可行代价选优；`SeedFitter` 仍零调用 | 上游默认 4 个种子，用 `SeedFitter` 拟合 graph 路径并用 `BestTracker` 选优；IK 端点仍是 1 个（`solve_pose` 的第四参数是 `return_seeds`，不是种子数） |
| **可验证性** | 无 CUDA 宿主时“对齐上游数值”的改动无法被证明 | 轨迹质量 parity 仍属 Tier 2（G3 blocked），没有门禁因此变红 |

剩余收敛路径（全部在 `curobo-solver` 内）：

1. STATE cspace 下 4b 绕障 fixture 的局部极小（`cspace_state` 默认仍为 position-only，见 §7.2）。

完成之前，bench 的 `trajopt` / `planning` 两行仍是**不同算法**的对比：上游那一列包含
批量种子、自碰撞与 retiming，不能读成“同一算法在两种硬件上的差距”。

### 7.3 `MotionPlanner` 的尝试策略

```
attempt 0            attempt 1            attempt 2 ...
直接优化 ──失败──▶ 图种子 + 优化 ──失败──▶ 图种子 + 优化
                     ↑ graph_attempt_after = 1 生效
```

* `max_attempts` 默认 2；`stop_on_success` 默认 true。
* 成功判据同时看 `status`、`success[]`、端点误差与碰撞裕度。
* `reset_seed()` 在障碍物位姿变化后清空图节点；`reset_cuda_graph()` 在形状/调度
  变化后重新捕获。
* `telemetry()` 中的 `constructed_solvers` 恒为 1、`reused_calls` 递增，是
  “没有在热路径重建求解器”的可观测证据。

### 7.4 图搜索

`BidirectionalRrt` / `PrmPlanner` 只负责**采样与连接**；边的合法性完全由
`EdgeValidator` 决定，而规划器传入的是与轨迹校验相同的精确扫掠碰撞。
`HaltonSchedule` 保证同一 `sampler_seed` 下采样顺序完全一致。

`BidirectionalRrt::check_samples_feasibility(samples, validator, env_query_idx)`
与 `MotionPlanner::check_samples_feasibility(samples: &Tensor)` 是 Python
`BiRRTPlanner.check_samples_feasibility` 的 Rust 对应面：逐行精确 `state_valid`，
不做插值或分段采样；空批次返回空掩码且不触碰 validator；`env_query_idx` 必须
每样本一项且小于 `max_batched_lanes`，经 `EdgeValidator::state_valid_with_env`
解析（默认实现忽略环境并转发 `state_valid`，既有实现者无需改动）。Python 的
`clone_output` 在 Rust 没有对应物——返回的掩码是自有的。

### 7.5 批量规划

`BatchMotionPlanner` 为每个容量槽位持有一个独立 `MotionPlanner`（构造期建好）。
批次结果逐问题给 `BatchProblemOutcome`；某行失败不影响其他行。适合
RL/并行评估，但**不要**按锁定关节值做规划器缓存。

### 7.6 MPC

* 每帧：`update_current_state` → `optimize_action_sequence` → 取 `next_action`。
* `candidate_dts` 会被逐次评估并按代价排名，`accepted_candidate` 指出采用哪个。
* `tail()` 可回填为下一帧的种子轨迹，形成 warm start。
* `MpcStatus` 区分冷启动/热启动成功与拒绝，`cost_limit` 是接受阈值。

### 7.7 生命周期与热路径规则

| 操作 | 正确做法 | 反模式 |
| --- | --- | --- |
| 构造规划器 | 每个机器人/任务配置一个，构造后 `warmup` | 在控制循环里 `new` |
| 更新障碍 | `update_world(scene)`（替换整个场景）后 `reset_seed()` | 每次请求重建 planner |
| 移动单个障碍 | 用同一容量重建 `Scene` 再 `update_world` | 超出容量的增量插入 |
| 锁定关节数值变化 | 仅当碰撞模型不足时才更新；必要时重建并重新预热 | 按夹爪开合缓存 planner |
| 抓取物体 | `AttachmentManager` 安装球体 + 合并载荷惯量 | 只做视觉附着不做碰撞 |
| 结束使用 | `destroy()` | 依赖 Drop 释放设备资源 |
| 形状/调度变化 | 重新捕获图 | 复用旧图 |

---

## 8. 碰撞体系

```
URDF/资产 ──▶ KinematicsModel.spheres ──▶ 每链接球体（可 fit/morphit 拟合）
                                              │
                 ┌────────────────────────────┼───────────────────────────┐
                 ▼                            ▼                           ▼
          SelfCollision                SceneCollision              SweptCollision
        (球对自碰撞)                (球 vs 场景基元/BVH)        (扫掠状态逐点精确)
                 │                            │                           │
                 └──────────────┬─────────────┴───────────────┬───────────┘
                                ▼                             ▼
                        cost::CollisionTerm            Scene::swept_sphere_outside
                        (距离 + 梯度缓冲)                (保守上界，跳过精确查询)
```

* **容量**：`SceneCapacity { cuboid, mesh, capsule, cylinder, sphere, voxel_grid,
  voxels_per_grid }`，默认 `{cuboid: 8, mesh: 2}`，与部署契约一致。
* **网格**：`TriangleMesh` = 三角列表 + 确定性 BVH + 最近点/有符号距离/射线查询。
* **球体拟合**：`fit_spheres_to_mesh` 在确定性体素网格上取内切球，
  `cluster_fit_mesh` 用 Cluster 法（占用体素单元 → 最远点种子 → Lloyd 质心 →
  精确最远角包围半径）给出**完整包含每个单元**的可变半径球，
  `morphit_sphere_fit` 用 MorphIt Adam 目标精修，`compute_sphere_fit_metrics`
  报告覆盖率/突出量/空隙。Cluster 的 CPU 端口以顺序 `f32` 归约代替 Warp tile
  归约，末位可能与 GPU 不同，但确定性一致。
* **附着体**：`AttachmentManager` 把抓取物的球体装进指定链接，并可与链接惯量
  合并；不需要重建规划器或模型。`attach_from_scene` 在**首个障碍物坐标系**
  拟合（与 Python `#763` 一致），默认跟随该障碍物的**当前**世界位姿；
  `attach_from_scene_with_offset` 用显式 offset 覆盖，`Se3::IDENTITY` 复现旧的
  世界系拟合行为。
* **多环境**：`MultiEnvScene` 每环境一个独立 `Scene`，
  `SceneCollision::forward_multi_env` 按批行索引环境，环境间不可越界访问。

---

## 9. 轨迹与时间最优

| 概念 | 类型 | 作用 |
| --- | --- | --- |
| 控制多边形 | `SplineTrajectory` `[B, C, D]` | 含边界支撑，描述 `C-3` 个三次 span |
| 求值 | `SplinePath::sample_progress` | 借用多边形，写入调用方缓冲，逐样本零分配 |
| 均匀时间 | `UniformTiming` | 每 span 固定秒数 |
| 时间最优 | `TimeOptTiming` + `TimingBasis` | 钳制三次平方速度曲线，正/反查表 |
| 重定时 | `TimeOptSolver` | 凸内点解 + 四族约束全局校验 |
| 稠密化 | `interpolate_into` | 位置/速度/加速度/加加速度 |
| 执行 | `TrajectoryExecutionManager` | 逐条命令索引，不分配、不同步 |
| 种子拟合 | `SeedFitter` | 图路径 → 动作结 + 所需时间步 |

时间最优的硬保证：**要么返回一条满足速度/加速度/力矩/加加速度约束的轨迹，
要么返回 `TrajectoryError`**，不存在“看起来跑完但超限”的中间态。

---

## 10. 感知与建图

1. **深度过滤**：`DepthFilter` + `FilterDepthConfig` → `FilteredDepth`。
2. **机器人分割**：`RobotSegmenter` → `RobotMask`。
3. **存储**：`BlockSparseStorage`（每通道一个预分配块池，块分配/回收/衰减零分配）。
4. **积分**：`integrator_tsdf`（相机投影 + LiDAR 投影）→ TSDF。
5. **ESDF**：`integrator_esdf`（站点初始化 + JFA + 解析 + 按轴平滑）。
6. **提取**：`extractor_voxels`（表面体素/点）、`extractor_mesh`（marching cubes）。
7. **语义**：`filter_semantic`。
8. **位姿**：`raycast_tsdf` + `refiner_pose`（`RaycastPoseRefiner`），
   `detector_pose` 在共享标定精修上做物体位姿检测。
9. **几何对象**：`geometry_object` 的 `RigidObject` / `ArticulatedObject`。
10. **生命周期**：`Mapper` 组合上述阶段，`checkpoint` 支持块检查点导入导出。

所有阶段消费调用方数组、返回复用缓冲视图；没有传感器驱动，也没有 CUDA 依赖。

---

## 11. GPU 后端与内核

### 11.1 能力协商

```rust
let selection = cli::select_capable_backend(BackendKind::CubeClWgpu)?;
// 缺 KernelLaunch/HostTransfer 等能力 → CapabilityError::Missing
```

* 能力在**注册内核时**校验，不是运行到一半才发现。
* `DispatchGraph` 需要显式能力；硬件图捕获只存在于 CUDA/HIP。
* CPU 后端（`CpuBackend`）串行执行参考内核，是可移植适配器的对照基准。
* `CubeClCpu` 仅一致性测试；生产策略下永不选中。

### 11.2 内核与双实现

* 29 个 `CoreKernel`（13 核心 + 6 trajectory + 11 mapper），每个都有：
  1. CubeCL 源（可移植），
  2. `reference` 主机实现（CPU oracle），
  3. 固定形状 `Fixture`/`CoreShape`，把形状变成 `KernelSpec` 注册到后端。
* `run_reference` 是本机 oracle，`time_reference` 给参考耗时；
  `capability_matrix` 报告每个内核在各后端的 `Support`（含 `Unmeasured`）。
* 策略：没有内核需要逃逸舱；没有手写 WGSL/MSL；没有直接 CUDA 内核。
  细节见 `crates/curobo-kernels/ESCAPE_HATCH.md`。

---

## 12. Artifact 契约

```
<artifact>/
  artifact_fixture.json        # 索引（INDEX_FILE）：robot、kind、manifest 列表、张量校验和
  kinematics.json / ik.json / rollout.json / trajopt.json
  rrt.json / motion.json / mpc.json / mapper.json
  *.bin                        # 原始小端张量
```

> 索引文件名在代码中是常量 `INDEX_FILE = "artifact_fixture.json"`；这是示例
> fixture 的名字，其他导出物只要索引结构与 schema 一致即可。

* **写入方**：`cpp_runtime/robot/tools/export_robot_aot.py`（C++ 侧导出），
  Rust 侧可用 `ArtifactBundle::export` 原样重写并重算校验和。
* **读取方**：`ArtifactBundle::open` 校验索引 → manifest schema → 张量大小与
  SHA-256，任何不一致都是 `ArtifactError`。
* **版本化迁移**：C++ 消费方通过这份版本化契约迁移；Rust 侧**没有** C ABI，
  也没有 opaque handle 兼容层。
* **fixture 语义**：`kind = "fixture"` 表示“契约/示例用”，不含设备代码；
  真实 CUDA artifact 需要 CUDA 宿主，超出本工作区示例范围。

---

## 13. Python 绑定

`curobo_py` 是唯一的 Python 入口，PyO3 + `maturin` 构建。典型用法（与
`crates/curobo-py/examples/mujoco_replay.py`、`piper_control.py` 一致）：

```python
import curobo_py

robot = curobo_py.Robot(".../piper_gripper_center.yml", ".../assets")
print(robot.joint_names, robot.tool_frames)

scene = curobo_py.Scene()
scene.add_cuboid("table", [0.0, 0.0, -0.1, 1.0, 0.0, 0.0, 0.0], [0.8, 0.8, 0.2])
robot.update_scene(scene)

ik = robot.solve_ik("gripper_center", [0.30, 0.0, 0.10, 1.0, 0.0, 0.0, 0.0])
goal = ik.positions                    # 扁平 List[float]，顺序见 ik.joint_names
start = [0.0] * len(goal)              # 或测量得到的关节角
planner = curobo_py.Planner(robot, scene)
solution = planner.plan_cspace(start, goal)
print(solution.success, solution.status, len(solution.positions))
```

约定：

* 位姿一律 `xyz + wxyz` 的 7 元组。
* `IkSolution` 含 `success`、`positions`、`joint_names`、`position_error`、
  `rotation_error`。
* `PlannerSolution` 含 `success`、`status`、`positions`（扁平化 `[T*D]`）、
  `joint_names`。
* 绑定层只做值转换与有限性校验；规划器复用与场景更新语义与 Rust 侧一致。

---

## 14. 可视化契约

`curobo-viewer` 输出 USDA 文本：`ViewerSceneBuilder` 组装
`ViewerScene { SceneObject, RobotLink, ViewerSphere, TrajectoryFrame }`，
`UsdWriter` 序列化，`parse_usda` 可回读。它不启动查看器、不依赖 Python/C++，
适合把规划结果交给任意 USD 生态工具。

---

## 15. 测试与验证

| 层级 | 内容 | 命令 |
| --- | --- | --- |
| 单元测试 | 701 个 `#[test]`（分布在 93 个文件），覆盖数学、张量校验、优化器 golden、图采样等 | `cargo test --workspace` |
| 集成测试 | 63 个 `crates/*/tests/*.rs`，覆盖 CLI、artifact、内核一致性、图、求解器 | 同上 |
| 解析夹具 | `curobo-parity` + `rust/fixtures/golden`，按 manifest 容差比较 | `cargo test -p curobo-parity` |
| 差分矩阵 | 60 case：golden / native_cpp / delegated | `cargo test -p curobo-differential --test differential` |
| 基准 | `curobo-bench` corpus + report | `cargo test -p curobo-bench`（冒烟） |
| 静态检查 | `cargo fmt --check`、`clippy -D warnings`、`cargo deny check licenses` | CI |
| 打包 | `cargo package --list -p curobo-gpu` | CI |

CI（`.github/workflows/rust-ci.yml`）在 CPU-only runner 上跑格式、许可、clippy、
workspace 测试、docs、基准冒烟与打包内容检查；Linux 用 lavapipe Vulkan ICD
跑 `cubecl-wgpu` 并上传 adapter limits。Metal 与 CUDA job 由仓库变量门禁，
未配置 runner 时写 `*_RUNNER_UNAVAILABLE` 阻塞证据，**不会**报通过。

---

## 16. 性能与基准

稳态延迟的前提是：

1. **构造一次**：每个机器人/任务配置一个 `MotionPlanner`（或按容量分配
   `BatchMotionPlanner`），不在请求循环里 `new`。
2. **预热**：`warmup` 覆盖直接分支、图分支、目标 goal-set 规模；
   首次编译/图捕获不计入测量。
3. **零分配热路径**：复用 `KinematicsState` + `KinematicsWorkspace`、
   `SplinePath` 求值缓冲、`TrajectoryExecutionManager`、场景容量。
4. **保持图派发开启**：固定形状/调度下复用已捕获的 `DispatchGraph`，
   只有形状或调度变化才 `reset_cuda_graph()` 重新捕获；调试时才关。
5. **不在热路径做主机↔设备往返**：批量、固定形状、预分配。

`PlannerTelemetry`（`calls`、`attempts`、`graph_paths`、`reused_calls`）是判断
上述前提是否被破坏的第一手证据。

---

## 17. 已知差距与路线

分阶段、带验收标准的改进计划见 [`ROADMAP.md`](ROADMAP.md)；与上游 Python 的
接口/算法/性能/parity 差异与证据见 [`PARITY.md`](PARITY.md)。

| 差距 | 影响 | 现状 |
| --- | --- | --- |
| 无 CUDA 宿主 | Python-oracle 与 CUDA parity 无法测量（门禁 G3） | 只声明 Tier 1 自洽 |
| 示例只支持 Franka fixture | 其他机器人需匹配的模型与示例配置 | 文档明确 |
| 条件 CUDA 图未发布 | waypoint 规划在图重放下仍是主机循环 | T59 跟踪 |
| `curobo-rollout` 仅占位 | 无独立 rollout API | 语义暂由 cost/optim 承担 |
| 映射与碰撞示例用合成输入 | 不含相机/仿真器/硬件 I/O | 示例范围内可接受 |
| 无 C ABI | 只能通过 artifact 契约或 PyO3 集成 | 刻意设计 |
| curobo-py 门面未暴露新公开名 | `ClusterSphereFitter`、`check_samples_feasibility`、具名 voxel 访问器在旧 7 符号 shim 中尚不可达 | 面层正在 `rust-python-api-parity` 分支重写，随其落地 |
| 原始位姿入口的阈值只在 curobo-py | `Se3` 构造已在 `1e-7` 前重归一，`1e-7..=1e-6` 带只能由 `Scene::validate_obstacle_pose` 拦下 | 已接入 `curobo-py::pose_to_se3`；其他原始 7 值入口按需接入 |
| `#773` 的 `goal_query_idx` 未移植 | 本端口一次查询一个 goal，`check_samples_feasibility` 只覆盖 `env_query_idx` | 已在 API 文档记录；多 goal 查询需要时再加 |
| 按环境区分的附着 offset 未移植 | 上游 `#812` 用 `Pose.from_batch_list` 每环境解析 offset，`AttachmentManager` 只接受一个 `&mut Scene` | 单环境 API 限制，记录而非伪装 |
| `add_*`/`update_*` 仍列出 `DegeneratePose` | 已校验的 `Se3` 不可能携带退化四元数，该分支实际不可达 | 真正的 `1e-6` 门禁在 `Scene::validate_obstacle_pose`；文档已注明不可达，收敛留待下一 pass |
| `cluster_fit_mesh` 对平面网格更严格 | 零厚度包围盒直接 `MeshVolume` 错误，上游会继续体素化 | 刻意偏差，测试已固化 |
| `ClusterMeshFitResult.fit` 保留禁用槽 | 上游 `cluster_fit_mesh` 只返回启用球 | 便于审计 `cell_groups`，文档标注 |
| 网格体素化的 SAT 容差有 1 µm 绝对下限 | `separated_along` 的 `scale.max(1.0)` 让亚毫米网格的投影容差不再随尺度缩小，壳层偏厚（保守，不会漏覆盖） | 与 `ROUNDING_GUARD` 一并可调 |
| `MotionPlannerError::Graph(String)` | 丢失 `GraphError` 结构，测试匹配 Debug 文本 | 需要类型化变体 |
| 大网格分配不可失败 | `cluster_fit_mesh` 的 `MAX_GRID_POINTS` 上限内用 infallible `vec!` | 可加 `try_reserve` 或下调上限 |
| `TrajOptSolver` 的代价覆盖与种子策略仍小于上游 | 已是梯度型有界 L-BFGS-B（knot 伴随、零分配、5 组代价），但缺 STATE 五维正则 | 原因与剩余收敛路径见 §7.2.1；轨迹质量 parity 仍待 Tier 2（G3） |

### 17.1 上游 Python 同步记录（`origin/main` 至 `6ff3042`）

2026-12 合并了官方 15 个提交（基线 `163e335`）。逐条判定：

| 提交 | 结论 |
| --- | --- |
| #812 场景缓存统一 / voxel 单位与局部写 | **已移植**：`bounds`、`update_voxel_cells`、`find_by_name`、位姿校验；先查容量、再拒同类别重名（跨类别允许；mesh 的重名规则比上游更严） |
| #763 / #764 附着拟合坐标系与单球 batch 维 | **已移植** #763：在首个障碍物坐标系拟合，默认跟随其当前位姿，显式 offset 覆盖；#764 N/A（`Vec` 不存在 batch 维挤压问题） |
| #811 碰撞 kernel 按障碍物类型编译 | N/A：CubeCL 路线无 AOT cubin 与 CUDA graph；若导出 AOT 需按类型独立编译 |
| #787 mesh SDF 梯度符号 | **已一致**：本端口早就返回 `-grad(sdf)`；本次只改文档并加内部/外部梯度测试 |
| #786 Cluster 球拟合 | **已移植**：`sphere_fit_cluster.rs` + `cluster_fit_mesh` |
| #773 RRT 样本可行性 | **已移植**：`BidirectionalRrt` / `MotionPlanner::check_samples_feasibility`；`goal_query_idx` 未移植（单 goal 查询） |
| #775 CUDA 设备属性统一 | N/A：无 CUDA 后端；`curobo-gpu::DeviceProperties` 是 CubeCL adapter 限制 |
| #780/#781 Pose 单位置构造 / squeeze 后同步 batch | N/A：`Pose` 恒持 position + quaternion，`from_position` 已支持任意 batch |
| #779 camera resolution clone | N/A：`CameraObservation` 无 resolution 元数据，`Clone` 即深拷贝 |
| #784 MPC `multi_env` / `max_batch_size` | **已实现为控制器向量**：`BatchMpcController`（`crates/curobo-solver/src/batch_mpc.rs`）为每个环境各持一个完整 `MpcController`，容量上限 `BATCH_MPC_CAPACITY_LIMIT = 1024`（超出以 `MpcError::CapacityTooLarge` 在构建前拒绝、空批次直接拒绝），`step_all(&[JointState])` 逐环境返回 `Vec<Result<MpcStatus, MpcError>>`，`next_action(env_idx)` 借用不拷贝，失败/变异只留在本环境。与 `BatchMotionPlanner` 同构：不重写批量优化器。**仍缺**（相对上游 `MpcSolver`）：无共享 lane 权重（每环境只有自己的 `MpcConfig`）、无 per-frame 权重、无 CUDA graph seed；每环境目标是固定关节/Cartesian 目标而非上游每环境 goal 张量。Python 绑定（`curobo-py`）尚未暴露批量 MPC 门面，目前只有 Rust 面；构造是按环境计费（各持一个 trajopt 优化器与碰撞缓冲），必须一次构建、复用 |
| #790 MPC `tool_frames` 子集校验 | **部分等价 + 债务**：tool-frame **目标**面存在——`MpcController::update_goal_tool_poses` 接收 `GoalToolPose`，多帧 goal 经 IK 端点校验并逐帧求值（两帧模型实测两帧位置/四元数误差 ~1e-7）；模型有两帧而 goal 只给一帧时以 `MpcError::CartesianGoal` 拒绝，不会静默只用第一帧。`MpcRelativeTransformTarget` 已带 `tool_frames`，`MotionPlanner::update_tool_relative_transform_criteria` 也可用。**债务**：`MpcConfig` 没有上游的 `tool_frames` 字段（不能把模型帧裁成一个子集作为绝对 goal；只能靠相对变换目标），也没有每帧权重/启用开关 |
| #778 无 Triton 关闭 `torch.compile`、#805 文档构建 | N/A：纯 Python/CI |

**Tier 2 说明**：Cluster 拟合、附着坐标系、样本可行性均只有 Tier 1（解析/自洽）
证据；本机无 CUDA 宿主，Python-oracle 与 CUDA parity 仍按门禁 G3 记为 blocked。

---

## 附录 A · crate 速查

| crate | 规模（行） | 一句话 |
| --- | --- | --- |
| `curobo-perception` | ~17k | 深度过滤、TSDF/ESDF、网格与位姿精修 |
| `curobo-optim` | ~15k | L-BFGS/CG/GD/LM/MPPI/ES 与线搜索 |
| `curobo-collision` | ~12k | 场景基元、BVH、球体拟合、扫掠与附着 |
| `curobo-kernels` | ~10k | 29 个内核的 CubeCL 源 + CPU 参考 |
| `curobo-cost` | ~9.8k | 9 类代价与代价管理器 |
| `curobo-trajectory` | ~8.7k | B 样条、时间律、时间最优 |
| `curobo-model` | ~8k | YAML/URDF/XRDF 解析与建模辅助 |
| `curobo-solver` | ~6k | IK / TrajOpt / MPC 编排 |
| `curobo-kinematics` | ~5.2k | FK、雅可比、逆动力学、DOF 归约 |
| `curobo-gpu` | ~4.9k | 后端契约、能力、图捕获 |
| `curobo-parity` | ~4.2k | 解析夹具一致性 |
| `curobo-types` | ~4.1k | 共享值类型与布局校验 |
| `curobo-core` | ~4k | f32 几何、运行时、伺服 |
| `curobo-io` | ~3k | Artifact 读写 |
| `curobo-bench` | ~2.7k | 基准框架 |
| `curobo-motion` | ~2.6k | 规划门面与尝试策略 |
| `curobo-differential` | ~1.9k | Rust ↔ C++ 差分矩阵 |
| `curobo-calibration` | ~1.6k | 位姿/手眼标定 |
| `curobo-graph` | ~1.6k | 双向 RRT / PRM |
| `curobo-viewer` | ~1.2k | USDA 可视化契约 |
| `curobo-retarget` | ~800 | 动作重定向 |
| `curobo-cli` | ~770 | CLI 与示例共享实现 |
| `curobo-py` | ~440 | PyO3 绑定 |
| `curobo-rollout` | ~6 | 占位 |

## 附录 B · 术语

| 术语 | 含义 |
| --- | --- |
| Artifact | C++ 导出的 JSON manifest + 原始张量目录，版本化契约 |
| Fixture | 契约/示例用 artifact，`kind = "fixture"`，不含设备代码 |
| Golden | `rust/fixtures/golden` 下的解析夹具，带容差 manifest |
| Tier 1 / Tier 2 | 自洽与解析夹具 / Python-oracle 与 CUDA 跨实现 parity |
| G3 | 当前环境缺少 CUDA 宿主的门禁，阻塞 Tier 2 |
| Capability | 设备能力位，缺失即类型化错误，不回退 |
| Solution / Seed | IK 返回的每问题 K 个解 / 求解前评估的 S 个种子 |
| Goal set | 一个链接可有多个候选目标位姿，`G` 维 |
| Warmup | 构造后对代表性请求预热，覆盖分支与图捕获 |

## 附录 C · 文件地图

```
rust/
  Cargo.toml                 # 工作区成员、依赖、版本与许可
  rust-toolchain.toml        # Rust 1.95 + clippy/rustfmt
  README.md                  # 快速上手（本文的简版）
  RELEASE_NOTES.md           # 后端支持与已知差距
  RUST_ARCHITECTURE.md       # 本文
  RUST_PLANNING_WALKTHROUGH.md  # 一次规划请求的逐函数走读
  crates/                    # 24 个 crate
  fixtures/
    artifacts/franka/        # 示例 artifact（8 manifest + 张量）
    golden/                  # 解析夹具
  tools/                     # export_golden.py、make_differential_matrix.py 等
  probes/  spikes/           # 可行性探针与 CubeCL spike 报告
  deny.toml                  # 许可审计
```
