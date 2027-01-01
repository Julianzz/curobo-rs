# cuRobo Rust 端口 · 后续改进计划 v2

基线：`local_main` @ `2767370`（领先 `origin/main` @ `6ff3042` 共 87 个提交）。
完整 facade 与 API gap matrix 在 `rust-python-api-parity` 分支；两分支自 `e438e48`
分叉，本地侧改动 123 个文件、分支侧 209 个、重叠 7 个文件（见 §4.1）。

这是一份**带证据**的计划：每条都写明现状（`path:line`）、要动的文件/函数、能实际执行的
验收命令、风险，以及"在没有 CUDA 宿主的条件下能否证明"。v1 里三处技术判断经复核
不成立，已在 §1 勘误。

---

## 0. 方向决策（2027-01）

**可移植优先**：CPU 参考 + wgpu/Metal 内核，CUDA 作为可选 `cudarc` 后端；
验证以"组件级 golden（Python 导出中间张量、Rust 显式容差断言）"为主，
行为 parity 为辅；`cuda_1_5x`/`baseline_present` 在 5090 与实现到位前保持 blocked。
细节与理由见 [`PARITY.md`](PARITY.md) §9。

## 1. 对 v1 的勘误（先读这一节）

| v1 说法 | 复核结果 | 证据 |
| --- | --- | --- |
| 松弛步"代价只有 cspace / tool-pose / scene collision 三组" | **下降过程只算两组**：`path_cost(&positions, None)` 不传 goal，tool pose 不参与下降；它只在 `evaluate_seed` 打分时算一次（`:1082`），随后被丢弃（`:1037-1041`） | `trajopt.rs:565`、`:1082` |
| "`path_cost` 已算 c-space/力矩/场景球梯度但未使用" | cspace 位置梯度存在，但在**合法的线性种子上恒为 0**（输入无 `current`/`state_dt`、`cspace_target_weight` 未设）；力矩梯度缓冲区被分配但**永远为 0**（`compute_effort(false)` 且权重 `[cspace_weight, 0.0]`）；场景球梯度存在但无人消费；**knot 空间（轨迹层）梯度根本不存在**——缺的是 spline 伴随，不是"接线" | `trajopt.rs:403-413`、`:411`、`:741-773`、`cspace.rs:551` |
| 验收"franka 20 题语料 100% 成功且末端误差不劣于现状" | 该语料是本地合成 `delta` 夹具（文件自述 "replace with robometrics subset after fetch"），bench 报告**没有末端误差字段**；仓库里唯一的末端断言是两连杆 `planner_golden_twenty_pose_problems` 的 ±0.02 | `fixtures/bench/corpus-subset-20.json`、`planner_golden.rs:167-212` |
| P0-2 `#773 goal_query_idx` 是未移植的能力 | 上游 `e170ad6` **只加了一层委托**；Rust 既无 goal 表也无 rollout 工具位姿度量，索引无处可选。真正缺的是文档契约，不是参数 | `resources_rrt_planner.py`、`curobo-graph/src/lib.rs:906-951` |
| P0-1"全部在 curobo-solver 与 curobo-trajectory 内" | 还要动 `curobo-optim`（实现 `Objective`）、`curobo-cost`（`CostManager` 与自碰撞项）、`curobo-kinematics`（`Dynamics`） | §3.1 |
| P1-7"facade 补齐新公开名" | 完整 facade 不在本分支；且在 parity 分支上这些新名字**同样未绑定**。必须先桥接分支 | `rust/crates/curobo-py/src/lib.rs:30-38`、`git grep` 于分支 |
| bench 表"两列各 30 次采样、finetune 25" | 代码默认 `trajopt_finetune_iterations = 6`（无 env 覆盖），README 写 25；Python 探针实际重复策略是 `{warm:3, fk:30, ik:10, plan:8}` | `bench/config.rs:163`、`fixtures/bench/README.md:111-113`、`.omo/evidence/.../bench_py.log:38` |

---

## 2. 可验证性分层（决定每项能声称什么）

| 层 | 现在能否证明 | 适用项 |
| --- | --- | --- |
| **T1 解析/自洽** | 可以，确定性夹具 | 梯度中心差分、TimeOpt/SeedFitter/插值 golden、代价项数值、错误类型、分配上限拒绝 |
| **T2 oracle 数值** | **blocked**，需授权的 CUDA 主机（G3） | 与 Python Warp kernel 的迭代/代价逐位比较、CUDA 线搜索、seed 排序在数值不一致时的取舍 |
| **T3 硬件基线** | **blocked by design**，需 RTX 5090 夹具 | `cuda_1_5x`、`baseline_present` 门禁 |

纪律不变：T2/T3 一律记 `blocked`，不写 PASS、不填数字。

下文的"三件套"固定指
`cargo test --workspace`、`cargo clippy --workspace --all-targets -- -D warnings`、
`cargo fmt --all -- --check`。

---

## 3. P0 · 正确性与契约

### 3.1 轨迹优化重构（v1 的 P0-1，拆成 8 个可独立提交的子项）

现状一句话：`solve_cspace`（`:542`）用线性种子，循环里只算两组代价，更新是把内点
朝目标推 `alpha = 0.1·step/horizon`（`:950`）；端点永不移动，因此 `solve_cspace` 的
端点误差恒为 0，碰撞是**拒绝**而非修复（`:566`、`:649`、`:662`）。

| 子项 | 动作（文件 / 函数） | 验收（T1） | 风险 | 量 |
| --- | --- | --- | --- | --- |
| **T1 knot 伴随** | 新模块 `curobo-solver/src/trajectory_objective.rs`：实现 `curobo_optim::Objective`（`line_search.rs:32-43`），参数为展平 `K×D` knot；用 `complete_cubic_controls`（`boundary.rs:90`）+ `cubic_basis` 位置行（`basis.rs:37`）把逐样本代价回推到 knot；把 `chain_spheres`（`objective.rs:244`）与 `sphere_joint_columns`（`solver.rs:1020`）从私有提升为 `pub(crate)` | 全轨迹目标函数的中心差分校验（两连杆 + cuboid + 末端位姿权重），容差模式照 `objective.rs:318-419` | 低（不接线前是纯新增） | L |
| **T2 接 L-BFGS** | `curobo-optim` **已有真正的有界 L-BFGS-B**：`lbfgs_b`（`scipy_quasi_newton.rs:150`，投影梯度 + box bounds），经 `ScipyOpt::new(config, layout, lows, highs)`（`scipy_opt.rs:326`）与 `ScipyMinimizeMethod::LbfgsB`（`scipy_opt.rs:457`）可达，但今天只被 `adapter_golden` 使用。T2 直接用它（不需要新算法），必要时先把它从"SciPy 适配器"提升为核心优化器；`Lbfgs::minimize`（`lbfgs.rs:876`）自身无界，夹步（`solver.rs:892` 的先例）只作为回退；删除 `relax_towards_goal`（`:950`） | 新增 golden：代价随迭代单调下降、端点误差 ≤1e-6、`dt ∈ (0, knot_dt]`；`cargo test -p curobo-solver --test trajopt_golden`、`-p curobo-motion --test planner_golden` 全绿 | **高**：`planner_golden.rs:201,210`（±0.02 与 `telemetry.successes==21`）、`planner_allocation_stability.rs:201-212`（1000 次预热调用**零分配**，任何每次调用增长的 L-BFGS 工作区都会红）、`trajopt_golden.rs:275`（cspace 种子与 pose 种子代价相等，T3/T4 换代价管理器会破）、`:154-155`（`iterations>0`、`valid_steps==total_steps`）、`:229` 的无解 reason 字符串（与 P0-8 同批）。今天 duration/cost 只有 `>0`/finite 断言（`:151-153`），不是风险点 | L |
| **T3 自碰撞 + 代价管理器** | 用 `RobotCostManagerCfg::build`（`manager_cfg.rs:156-206`）组装代价（今天是手搓三项 `:395-424`）；加 `self_collision_weight`（自碰撞 weight 1e4 在 `lbfgs_bspline_trajopt.yml:45`；`0.0025` 是**场景**项的 activation，`yml:39`；自碰撞 activation 默认 0.0，`collision_robot_scene_cfg.py:83`）与"无球模型则跳过"规则；注意 IK cfg 里已有同名 `self_collision_weight`（默认 5000，`curobo-solver/src/config.rs:46,81`），T8 要说明 trajopt 权重与它是两套配置；夹具改用带球的 `two_link_kinematics(true)` | 碰撞种子被**修复**（代价下降、末态碰撞为 0）；Franka 起始位姿自碰撞项为 0 | 中：起始位姿若有近接触会翻转语料成功率 | M |
| **T4 STATE cspace** | 五维权重 `[1e4,1e4,1e2,50,1e2]` + l2 `[1e3,1e4,5,0,1e4]` + activation 0.01；用 `JointStateBuffer` 的速度/加速度/jerk 与 dt 喂 `StateCSpaceCost`，并把基函数的导数行接进 T1 的伴随 | 解析值 + 过 spline 的差分梯度 | 中：会改变最优解形态 | L |
| **T5 多 seed + SeedFitter** | 新增种子入口（`solve_cspace_seeds`/`solve_pose_seeds`），用 `SeedFitter::fit` 的 `num_lanes` 轴（`seed_fitter.rs:876`）一次拟合多种子，`BestTracker` 选优；默认 `num_seeds=1` 保持现有语义，上游默认 4（`solver_trajopt_cfg.py:54`）作为 opt-in。**依赖未解**：T1 的目标是单个展平 `K×D`，`Lbfgs::minimize`/`LbfgsWorkspace::new(dim,…)` 都是单问题（`lbfgs.rs:773-779`、`:635-640`），而 `SeedFitter` 只产出 knots 与 `required_dt`；`num_seeds>1` 需要逐 lane 的工作区循环或批量目标函数，并与 `reset_seed` 的 IK 种子窗口交互 | 双 lane 拟合给出各自 `required_dt`，选优确定性可复现 | 中：`return_seeds` 语义被 `MotionPlanner` 消费 | M |
| **T6 TimeOpt retiming** | `TrajOptSolver` 持有 `Dynamics`（`curobo-kinematics`）；`TimeOptConfig::new(K,1,dof).with_reference(true)` + `TimeOptRequest` → `TimeOptTiming`；把"dt 由 `max_dt` 决定"换成上游语义"由动作增量与关节限位推导、夹在 [0.002, 0.2]"（界值在 `solver_trajopt_cfg.py:72,74`，推导见 `rollout_robot.py:350-390`）；上游 `enable_timeopt: True` 且 `enable_inverse_dynamics: True`（`:86,88`），即 retiming 默认开启 | 复用 `timeopt_golden` 夹具；断言 duration 与时间律一致、插值尊重它 | 中：默认开启会改变所有既有结果的时长，且会拒绝今天能过的路径（转 `TrajectoryError`） | M |
| **T7 结果契约** | 逐项代价 + 末端位置/旋转误差对外可见：`PathMetrics` 是私有（`:1120-1127`），`SeedEvaluation`（`:83-100`）已有两个误差字段，扩展它而不是另造类型；`success` 改为容差判据（位置 0.005、旋转 0.05，界值在 `solver_trajopt_cfg.py:56,59`，判定流程见 `processor_trajopt_result.py:1060-1085`） | 两连杆末端误差等于解析 FK 误差 | 低 | S |
| **T8 配置面与文档** | 加 `num_seeds`、独立 `knot_count`（今天 `trajectory_steps` 兼作"控制点数−1"且被 `validate_control_count ≥ 12` 约束，`layout.rs:253`）、容差、retime 开关（默认跟随上游开启，`solver_trajopt_cfg.py:86`）、自碰撞权重（与 IK cfg 的 5000 区分）；同步改写 §7.2.1 与 §17（"两组代价 / 无 knot 梯度"） | `cargo doc` 无新警告；§7.2.1 与代码一致 | 低 | S |

顺序：**T1 → T2 → T7 → T3 → T6 → T5 → T4 → T8**。T1/T2 让"真的有优化器"成立；
T7 先把结果契约补上，后面每一步的验收才有可比较的指标；T4 最后，因为它需要三阶
导数行且会改变最优解形态。

`curobo-trajectory` 一侧的 `SeedFitter`/`TimeOptSolver` 已有零调用；T5/T6 是**接线**，
不是新算法，这是本阶段相对乐观的依据。

### 3.2 契约与资源安全（v1 的 P0-2…P0-6 + 复核新增 4 项）

| 编号 | 现状 | 动作 | 验收 | 量 |
| --- | --- | --- | --- | --- |
| **P0-2** `goal_query_idx` 文档契约 | Rust 只接 `env_query_idx`（`graph/lib.rs:906-951`），注释谈了 `clone_output` 却没说 `goal_query_idx` 为何缺席 | 在 `lib.rs:883-905` 与 `planner.rs:991-1026` 写明"单 goal 契约"，并在 `feasibility_golden.rs` 加断言：掩码与 `plan_cspace(start,start)` 的接受度一致 | 测试表达了"加索引也不许改变结果" | S |
| **P0-3** 错误类型结构化 | `MotionPlannerError::Graph(String)`（`planner.rs:22-42`）把 `GraphError{EnvIndexOutOfRange,InvalidDimension,...}` 抹成 Debug 文本；`Solver(String)` 同理 | 改 `Graph(#[from] GraphError)`、`Solver(#[from] TrajOptError)`；`TrajOptError::Cost` 也持 `CostError`——**需先给 `CostError` 补 `Clone, PartialEq`**（`cost/error.rs:9-10` 目前没有）；改 4 处 `map_err`（`:542/:544/:721/:1057`）与 13 处 `Solver(String)` | `feasibility_golden.rs:174-197` 从比对 Debug 文本改为比对结构体 | M（因跨 crate derive） |
| **P0-4** 网格分配可失败 | `cluster_fit_mesh`（`sphere_fit_cluster.rs`）先 `checked_mul` 并把 `cells` 限在 `MAX_GRID_POINTS = 50_000_000`（`sphere_fit.rs:46`，检查在 `:746-752`，发生在分配前），所以"超大网格"已被挡住；未挡的是 `vec![false; cells]`（`:756`、`:776`，`Vec<bool>` 位压缩≈6 MB）、`queue`（`:777`）、`centers`（`:825`）与随后的球心数组——合法输入最坏约 1.1–1.7 GB 的**不可失败**分配；`Allocation` 变体（`:301`）已存在，`try_reserve` 路径在 `:882`，但网格路径没用 | 把网格路径的四处分配改走 `try_reserve`/`try_new_vec`，失败转 `Allocation`；`# Errors`（`:686-694`）显式列出 `Allocation`（现在只说"fit 的所有错误"） | 新增测试：`cells == MAX_GRID_POINTS+1` 在任何分配前返回 `MeshGridTooLarge`（固化现有顺序）；压测点用不可失败的 `queue`/`centers` 路径构造 `Allocation` | S/M |
| **P0-5** `DegeneratePose` 守卫与文档 | `Se3` 全部构造器都校验（`se3.rs:37-45`、`quat.rs:109-119`），`validate_pose`（`scene.rs:63-78`）不可能得到 ≤1e-6 的四元数；`DegeneratePose` 只能由原始 7 值入口 `validate_obstacle_pose`（`:470-477`）触发；14 行 `# Errors` 写错（`scene.rs:58-70` 已说明 `validate_pose` 按构造不可失败，缺的是各 `add_*`/`update_*` 的 14 行） | 改写 14 行文档；`validate_pose` 标注"按构造不可达"或降级为内部 `InvalidPose` | 新增单元测试：5e-7 的四元数被重归一化后通过（现有 `voxel_access.rs:505-552` 已证明） | S |
| **P0-6** 按环境附着 | `attach_from_scene(_with_offset)` 只收 `&mut Scene`（`attachment.rs:361-437`）；`MultiEnvScene` 已存在（`scene.rs:769-808`）但没接 `AttachmentManager` | 加 `attach_from_scene_multi(&mut MultiEnvScene, per-env handles, …, offsets)`：在 env0 首障碍坐标系拟合一次，逐环境解析世界变换；加 `MultiEnvScene::obstacle_pose(env, handle)` | 新测试：env0 位姿 A / env1 位姿 B ⇒ 两环境球分别在 A、B；显式 offsets 覆盖两者 | M |
| **P0-7**（新）地平线上界 | `max_dt` 只校验 `finite && > 0`（`trajopt.rs:362`），`max_steps = (duration/max_dt).ceil() as usize + 1`（`planner.rs:553-566`）后 `vec![0.0; max_steps * dof]`（未检查乘法），且 **1024 个结果槽各持一个 `[1, max_steps, dof]`**（`planner.rs:56`、`:567`、`:213`）；`max_dt` 取 1e-6 级别即 GB 级分配，`as` 饱和后 `*dof` 回绕 → 后续越界 | `validate` 加 `max_dt` 下界与 `max_steps` 上限（typed `InvalidConfig`）；`checked_mul`；结果槽按配置上限分配或按需扩展 | 新测试：极小 `max_dt` 得到 `InvalidConfig` 而非 OOM/panic | M |
| **P0-8**（新）失败分类 | `planner.rs:687` 与 `:749` 用 `unwrap_or_else` 把 `TrajOptError` 转成 `no_solution`，把畸形输入的 `TrajOptError` 变成 `NoSolution`，与真正不可行无法区分 | 传播 `MotionPlannerError::Solver/TrajOptError`；`no_solution` 只保留给优化器耗尽 | `trajopt_golden` 的 margin 无解用例改成匹配结构（与 P0-3 同批） | S |
| **P0-9**（新）容量截断 | `Storage::insert` 把索引 `as u32`（`storage.rs:217`），`SceneCapacity` 字段是无校验 `usize`（`:71-100`），`Scene::new` 不可失败（`scene.rs:100`）→ capacity ≥ 2³² 静默别名 | 加 `Scene::try_new`（`Scene::new` 保留为 `try_new().expect` 或 debug_assert），容量 ≤ `u32::MAX` | 新测试：超限容量得到 typed 错误；handle 不再别名 | S |
| **P0-10**（新）附着非原子 | `attach_from_scene_with_offset` 先 `detach`→`install`→循环 `set_obstacle_enabled(...)?`（`:429-435`），中途失败会留下"球已装、障碍已部分禁用"的半附着状态 | 先校验全部 handle（存活、类型支持、互不重复），再变更；install 放最后 | 新测试：含失效 handle 的请求返回错误且 scene 与 fit 状态不变 | S |

---

## 4. P1 · parity 与 API 面

### 4.1 分支桥接（新的前置项，非 v1 原条目）

完整 facade 在 `rust-python-api-parity`：28 个 `src/*.rs`（含 `trajopt_solver.rs`、
`timeopt.rs`、`batch_planner.rs`、`mpc.rs`、`sphere_fit.rs`、`retarget.rs`、`viewer.rs`），
gap matrix 在 `rust/crates/curobo-py/docs/api_gap_matrix.{json,md}`（2102 行：419
`BOUND_TESTED`、1280 `RUST_CAPABLE_UNBOUND`、325 `RUST_MISSING`、48
`EXPLICITLY_UNSUPPORTED`），校验脚本 `tests/check_gap_matrix.py`。

分叉重叠共 7 个文件，都是高改动面：
`.github/workflows/rust-ci.yml`（分支为绑定加了 curobo-py job）、
`rust/crates/curobo-collision/src/{lib,scene}.rs`、`rust/crates/curobo-motion/src/planner.rs`、
`rust/crates/curobo-solver/src/solver.rs`、`rust/crates/curobo-trajectory/src/timing.rs`、
`rust/crates/curobo-py/README.md`。

动作：以 `local_main` 为基底合并该分支（或反之，取决于哪边是主线决定），逐文件解冲突，
合并后**立即**跑三件套 + `check_gap_matrix.py`，并把新增公开名在矩阵里回填为
`RUST_CAPABLE_UNBOUND`（不是 `BOUND_TESTED`）。验收：合并提交 + 矩阵无
"体系外理由"的 UNSUPPORTED（允许的只有 `CUDA_ONLY`/`OPTIONAL_DEP_BEHAVIOR`/
`RUST_BLOCKED_ALGORITHM`/`OUT_OF_SCOPE_INTERNALS` 四类）。

> 这项需要你确认主线归属。若 parity 分支已过期，也可以选择"只移植
> `curobo-py/{docs,tests}` + 逐文件重建 facade"。

### 4.2 绑定批次（在 4.1 之后）

| 批次 | 内容 | 测试 | 量 |
| --- | --- | --- | --- |
| **A 薄名字** | `MotionPlanner::check_samples_feasibility(_with_env)`、`Scene::{voxel_bounds, update_voxel_cells, find_by_name, validate_obstacle_pose, add_mesh, remove, add_capsule, add_cylinder}` | 每名一条 happy + 一条错误路径（重名、1e-7..1e-6 四元数带）；`cargo test -p curobo-py` | S/项 |
| **B 球拟合句柄** | `ClusterSphereFitter` + `cluster_fit_mesh` + 两个 cfg 与两个 result（含 `fit` 禁用槽、metrics） | Franka `panda_link*` 网格走 `Robot` 资产根，覆盖率/外凸与 Rust golden 一致；两处刻意偏差（零厚度 `MeshVolume`、保留禁用槽）作为文档化参数 | M |
| **C 有状态句柄** | `BatchMotionPlanner`、`MpcController`、`AttachmentManager`、`TimeOptSolver` | 复用测试（构造一次、两次规划、telemetry 不降）；容量/`Destroyed` 错误；候选排序形状 | M/项 |
| **D 错误映射** | `curobo-py/src/error.rs:9-16` 把所有错误压成 `PyValueError`；`planner.rs:72` 把 `status` 变 `Debug` 字符串 | 配置错→`ValueError`、输入错→`TypeError`、求解失败→`RuntimeError`；`status` 以稳定枚举名暴露 | S |

### 4.3 MPC 与 §17.1 登记纠偏（复核新增）

- Rust `MpcConfig` 只有 8 个字段（`mpc.rs:138-155`，其中 `candidate_dts` 是向量），无 `tool_frames` 字段、无 multi-env、
  单固定关节目标；上游 `MPCSolverCfg` 有 20 个 dataclass 字段 / 37 个 `__init__` 参数，`MPCSolver` 有 58 个方法/属性。这是**仅次于轨迹优化的
  用户可见差距**。
- 复核结论（E2-6）：tool-frame **目标**面并非缺失——多帧 `GoalToolPose` 经 IK 端点逐帧求值
  （两帧模型回归测试两帧误差 ~1e-7），部分帧 goal 会被 `MpcError::CartesianGoal` 拒绝；
  `MpcRelativeTransformTarget`/planner 的相对变换接口已带 `tool_frames`。真正的债务是
  `MpcConfig` 没有上游的 `tool_frames` 子集/每帧权重面。
- 单环境单 batch 已按 `PARITY.md` §8 第 5 条的决策落地为控制器向量：`BatchMpcController`
  （`crates/curobo-solver/src/batch_mpc.rs`，`BATCH_MPC_CAPACITY_LIMIT = 1024`）为每环境
  各持一个完整 `MpcController` 并逐环境返回结果，与 `BatchMotionPlanner` 同构，不重写批量
  优化器。仍缺（相对上游 `MpcSolver`）：无共享 lane 权重、无 per-frame 权重、无 CUDA graph
  seed；Python 绑定未暴露批量 MPC 门面。构造按环境计费，必须一次构建、复用。
- §17.1 的 `#784`（MPC multi_env/max_batch_size）已从债务行改为"已实现为控制器向量"，
  `#790`（MPC tool_frames 子集校验）仍为债务行，写明已核实的 tool-frame 目标面。

### 4.4 上游同步流程化

保留 v1 的"一提交一行"做法，并补两条硬规则：
1. `N/A` 必须写**等价性理由**（不是"我们没这个输入"）。
2. 涉及公开 API 的条目，同步更新 gap matrix 与 §17.1，否则视为未完成。

---

## 5. P2 · 证据与性能

复核发现 bench harness 有 7 处会削弱证据可信度的问题，逐条修：

| 编号 | 问题（证据） | 动作 | 验收 |
| --- | --- | --- | --- |
| **P2-1** | `backend` 只是标签：adapter 完全忽略它（`adapters/mod.rs:73-79`），`portable` 又硬编码 `CubeClWgpu`（`portable.rs:27`），于是 `native_cpu` 报告里同时存在 wgpu 数字 | 报告区分 `adapter_backend` 与 `portable_backend`；加 `CUROBO_BENCH_PORTABLE=0/1` | 报告 schema 字段自洽；CPU-only 主机可完全跳过 GPU 段 |
| **P2-2** | CI 把退出码 2 当通过，只要出现两条 `blocked`（`rust-ci.yml:74-85`） | 只接受"预期 blocked 集合"；出现非预期 `Fail` 即失败 | CI job 对注入的假失败能红 |
| **P2-3** | README 预算漂移：finetune 25 vs 代码 6（`config.rs:161`）；"两列 30 次"vs Python 3/30/10/8（`bench_py.log:38`） | 预算从报告里读、README 由报告生成；Python 重复策略写进报告字段 | README 表格不再手写这些数字 |
| **P2-4** | `plan_pose` 无 adapter，Python 的 12.494 ms 没有对手 | 加 `Adapter::PlanPose`（`adapters/mod.rs:37-45` + `arm.rs`，`RobotEnv::tool_goal` 已有 `robot.rs:114-133`） | `jq` 统计 `.measurements` 中 `adapter=="plan_pose"` 的行数 == 20 |
| **P2-5** | 只有 `PortableComparison` 一处 GPU 批量数字，不是标准测量行 | 把 32,768 行自碰撞批测写成普通 `Measurement`（`adapter:"wgpu_self_collision_batch"`），wgpu 不可用时保持 blocked | `portable_2x_cpu` 与测量行同源同值 |
| **P2-6** | 跨实现结果只存在 `.omo/evidence/`（未跟踪），无 schema | 新增 `rust/fixtures/bench/measured/<impl>-<sha7>-<hw>-<backend>-<mode>.json`：`PerformanceReport` + `implementation`/`probe_repeat_policy`/`host_fingerprint`；配 JSON Schema | 旧 `BaselineContract` 读取忽略新字段；表可由这些文件生成 |
| **P2-7** | 对比流程全靠手工 SSH；`rust/probes/t43-external-probe/` 只有一次外探针，`rust/tools/` 的 3 个脚本都与对比无关 | `rust/tools/probe_python.py` + `rust/tools/bench_reproduce.py`：pin `f492df22…`、torch 2.7.1+cu126、warp 1.20.1、python 3.11.18、`Cargo.lock` 哈希、`nvidia-smi name/driver`；主机/凭据只从 env 读 | 一条命令产出与 README 同形的表；仓库内无 SSH 明文 |

**首次在托管 runner 上运行 `rust-ci.yml` 暴露的两类问题（2026-12）**：
`linux-wgpu` 任务把 ICD 写死成 `/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`，在
`ubuntu-latest` 上驱动不存在；已改为 glob 安装后的 `lvp_icd*.json` 并导出到
`GITHUB_ENV`。同一宿主上 4 个 `cuda_graph` 测试与 2 个 `wgpu_capabilities` 测试仍会在
没有适配器时 panic（`cubecl-wgpu` 内部直接 `unwrap`），与 P2-1 同源：测试应先调用
`probe_portable_adapters()`，无适配器时打印 blocked 并跳过，而不是 panic。在这两类
测试修好之前，`rust-ci.yml` 的 push 触发保持上游的 `[main]`，不在 `local_main` 分支
上每次推送都产生红色运行。

P2-8（原 P2-9）oracle 套件：**已完成**（A100 授权主机，七套 0 失败，落盘
`measured/python-f492df2-a100-0-cuda-warm.json`）。行为 parity 与组件 golden 也已在
该主机测出：20 题成功标志一致、端点最差 2.2e-4 m（`fixtures/bench/parity/`），FK/Jacobian/
球心在 1e-5 内（最差 1.8e-7，`fixtures/golden/oracle/`）；逐位轨迹 parity 仍 `blocked`。P2-9 分配回归：`planner_allocation_stability.rs:160-214` 已覆盖 `plan_pose`，
T2 完成后补 trajopt 的迭代/分配预算。

**可移植内核化（P2-10，未开始，下一步）**：`curobo-kernels` 已有 12 个
`CoreKernel` + 6 个 trajectory kernel 的 CubeCL 源、host 参考实现
（`run_reference`）与 `cubecl-wgpu` 一致性测试（`core_conformance.rs`，portable 2×
容差），批处理自碰撞在 32,768 状态上实测 200.6×（§4 的 200× 数字）。**但流水线
crate 尚未派发到这些内核**：`curobo-kinematics` / `curobo-solver` / `curobo-motion`
都不依赖 `curobo-kernels`，`native_cpu` 参考路径与内核是两套并行实现，只有
`curobo-bench::portable` 在跑批处理比较。渐进顺序（每步都以 `run_reference` 为
oracle、以 conformance 容差验收、保持 CPU 参考默认路径不变，并带"无 GPU 主机跳过"守卫）：
1. FK / Jacobian / 球心（`FkChain`、`JointJacobian`、`SpherePositions`）接到
   `Kinematics::forward` 的可选后端；
2. 碰撞度量（`SelfCollisionMetric` + 场景球-体距离）；3. 代价与 `LbfgsTwoLoop`；
4. 轨迹插值与 `TimeOptTiming`；5. 上述批处理自碰撞的流水线出口（规划 API 的批量查询）。
不承诺 CUDA 图捕获（`cuda_1_5x` 仍 blocked）。

---

## 6. P3 · 清理（其中 3 项是复核新增的真实 panic 风险）

- **P3-1** `cargo doc` 私有链接警告（`Cuboid::validate` 等）。
- **P3-2** `max_batched_lanes` 兼任环境上界：拆独立 env 上界或文档写明 "lanes == envs"。
- **P3-3** `ObstacleHandle::index()` 语义：Rust 复用最低空槽、Python 追加 `current_count`。
- **P3-4** `Storage::count()` 计入禁用项的理由。
- **P3-5**（新）`sphere_fit` 的 `expect` 在近 `f32::MAX` 坐标上会 inf 溢出 panic
  （`sphere_fit.rs:189/370/424`、`sphere_fit_morphit.rs:284/317/766`）→ typed `NonFinite`。
- **P3-6**（新）`attachment.rs:749-760` 的 `as u32` 与 `triangle[i] + offset`（>2³² 顶点
  时截断/回绕）。
- **P3-7**（新）`MotionPlanner::update_world`/`TrajOptSolver::update_world` 返回 `()`
  （`planner.rs:1199`、`trajopt.rs:534`）：容量不匹配与空场景无法区分 → 返回 `Result`。
- **P3-8**（新）`SelfCollision::setup_buffers` 的 `vec![0; batch*horizon*count]` 未检查乘法
  （`collision.rs:597`）、`batch.rs:138` 的 `with_capacity` 无上界 → 与 P0-7 同一类，按
  同一模式加上界（若 T2 后热路径允许，则合并进 P0-7 的提交）。

---

逐任务的执行形态（任务卡、验收命令、依赖、决策门）见
[`EXECUTION_PLAN.md`](EXECUTION_PLAN.md)。

## 7. 批次与依赖

| 批 | 内容 | 依赖 | 门禁 |
| --- | --- | --- | --- |
| **B1** | T1 + T2（伴随 + L-BFGS），P0-8 同批（原因：T2 会改无解路径的分类） | — | trajopt/planner golden 全绿；三件套 |
| **B2** | T7 + T8 + P0-3（结果契约、配置面、错误结构化，一起改文档） | B1 | `feasibility_golden` 结构化断言 |
| **B3** | T3 自碰撞 + 代价管理器 | B1 | 修复型测试 + 语料成功率不降 |
| **B4** | T6 retiming | B1 | `timeopt_golden` + dt 断言 |
| **B5** | T5 多 seed、T4 STATE cspace | B1、B3 | 各自解析/差分测试 |
| **B6** | P0-2、P0-4、P0-5、P0-6、P0-7、P0-9、P0-10（focused test；`planner.rs`/`trajopt.rs` 的改动需串行） | — | 各带 focused test |
| **B7** | 4.1 分支桥接 | — | 三件套 + `check_gap_matrix.py` |
| **B8** | 4.2 批次 A→D；4.3 MPC 范围决策 | B7 | facade contract 测试 |
| **B9** | P2-1…P2-7 harness 与脚本 | — | 报告 schema 与 CI 自检 |
| **B10** | P3 | — | 仅文档/警告/typed panic |

B7 与 B1–B6 可以并行（写作用域不重叠），但 B8 必须等 B7。
B1 是唯一"高风险且不可跳过"的一批；若 B1 的 ±0.02 与 telemetry 断言反复失败，退路是
保留松弛实现但把新优化器作为 `TrajOptConfig.optimizer` 的可选路径（明确标注非默认）。

---

## 8. blocked、需授权、明确不做

**blocked（不伪造）**
- G3 的逐位轨迹 / CUDA 数值 parity：行为 parity（20/20、2.2e-4 m）与组件 golden（1e-5 内）
  已在授权 A100 上测出，逐位轨迹比对仍不做且 gate 保持 `blocked`。
- `cuda_1_5x`、`baseline_present`：需 RTX 5090 夹具，仓库里**故意没有**。
- 条件 CUDA 图（waypoint 规划）在捕获后仍是主机循环：需 NVIDIA runner + 图捕获契约。

**需你决定/授权**
1. 4.1 的主线归属：以 `local_main` 合并 parity 分支，还是重建 facade。
2. P2-7 若进 CI，需要主机访问授权（脚本只从 env 读，不落明文）。
3. `/Users/liuzhenzhong/rustbuild`（75 GB cargo 缓存）是否删除。

**明确不做（带理由，且必须在 gap matrix 里落行）**

"不做"不等于"不登记"：§4.4 的规则要求每条都属于四个允许类别之一，否则就是
"体系外 UNSUPPORTED"。
- `curobo-rollout` 充实为独立 API：语义目前由 `curobo-cost`/`curobo-optim` 承担，
  `curobo-rollout` 只是 6 行占位，parity facade 也只绑了 `RosenbrockRollout`；登记为
  `OUT_OF_SCOPE_INTERNALS`，并补 `RolloutBase`/`RolloutRobot` 两行。
- perception 的 `SDFPoseDetector`（16 字段 cfg，`sdf_pose_detector_cfg.py`）：端口不在
  相机/仿真器 I/O 范围内，登记 `OUT_OF_SCOPE_INTERNALS`（不是"缺失"）。
- retarget 重写为 IK+MPC：上游是全局/局部 IK 流水线，Rust 是逐关节轴映射，标
  `DIVERGENT`（gap matrix 已有 3 行），不承诺对齐。
- C ABI：刻意设计，只有 artifact 契约与 PyO3。

---

## 9. 与 v1 的映射

| v1 | v2 |
| --- | --- |
| P0-1 | §3.1 的 T1–T8（原条目按"接梯度"描述，实际缺 knot 伴随） |
| P0-2 | §3.2 P0-2（降级为文档契约） |
| P0-3…P0-6 | §3.2 同名条目（补验收与量级） |
| （无） | §3.2 P0-7…P0-10（复核新增：地平线上界、失败分类、容量截断、附着原子性） |
| P1-7 | §4.1 分支桥接 + §4.2 绑定批次 |
| P1-8 | §4.4（补 N/A 理由规则） |
| （无） | §4.3 MPC 范围决策与 §17.1 纠偏 |
| P2-9…P2-12 | §5 的 P2-1…P2-9（拆细，含 7 处证据问题） |
| P3-13…P3-16 | §6 P3-1…P3-4，新增 P3-5…P3-8 |
