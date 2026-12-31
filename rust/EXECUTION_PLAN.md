# cuRobo Rust 端口 · 详细执行计划

本文件是 [`ROADMAP.md`](ROADMAP.md) 的**执行形态**：ROADMAP 回答"为什么做、做什么、
依据哪行代码"，这里回答"按什么顺序做、每个提交怎么验收、失败了怎么退、什么时候算做完"。
两者冲突时以 ROADMAP 的代码证据为准；本文件负责任务粒度与门禁。

基线：`myorigin/local_main @ 2767370`（与本地 `local_main` 一致）。所有任务都在
`local_main` 上以独立提交完成，推送 `myorigin` 前必须过一次全量门禁。

---

## 1. 状态快照（2026-12-31）

**已完成**
- 上游 15 个提交的移植与 §17.1 台账（`28d82c4` 起），三件套全绿。
- 轨迹优化差异的成因与收敛路径（ROADMAP §3.1、`RUST_ARCHITECTURE.md` §7.2.1）。
- 跨实现基准与口径说明（`rust/fixtures/bench/README.md`）。
- CI 基线对比：`.github/workflows/rust-bench-baseline.yml` + `rust/tools/compare_bench_reports.py`，
  三次运行实测（参考 → 参考 → 对比表 `0.77–0.89`，硬件门禁保持 blocked）。
- `curobo-bench` 的 portable panic 修复、`CUROBO_BENCH_PORTABLE` 开关、报告绝对路径。
- **第 1 轮执行（`0a8c372`/`ab47802`/`c9c8fee`）**：E0-1…E0-9 全部；T1 knot 伴随
  （FD 最差 7.9e-4）与 T2 有界 L-BFGS-B（4 组代价、零分配保持 0、判别性用例通过）；
  E3-3/4/5/6/9；E4-2…E4-6。工作区 761 测试全绿。
- **第 2–4 轮（`7e14f5b`/`aab866b`/`5c0121f`）**：T7 结果契约与容差、T8 配置面、T3 自碰撞
  （5 组代价，碰撞种子 14 次迭代修复到 0）、T6 retiming（`TimeOptTiming`，`retime=false`
  逐位复现）、E4-8 容量上界、E3-7 CI 门禁收紧；**E2-1 合并 parity 分支**（208 路径、
  4 文件 13 hunk），workspace 802 测试、api_contract PASS（23/23 模块、121/125 符号）、
  565 个 Python unittest OK。

**剩余（不是未开工）**
- E3-10 已用 A100 实测（七套、0 失败）；**数值 parity 仍 blocked**（只测时，不比轨迹输出）。
- 已知局限（有实测证据）：T4 `cspace_state` 保持 opt-in；multi-env MPC 仍是债务行；
  `num_seeds > 1` 时热路径分配计数为 N；retimed 与 uniform 时长随请求形状不同。

**blocked（不伪造）**
- Tier 2 Python-CUDA oracle parity（G3）。
- `cuda_1_5x`、`baseline_present`（RTX 5090 夹具缺失，故意不生成）。
- 条件 CUDA 图（waypoint）在捕获后仍是主机循环。

---

## 2. 执行原则与门禁

1. **提交粒度**：一个任务一次提交（T 项可再拆成"伴随 / 接线 / 契约"三次）。提交信息
   前缀按类型：`feat(rust):`、`fix(rust):`、`docs(rust):`、`ci(rust-bench):`。
2. **focus 先行**：每个任务先跑自己的一两个 test target，再跑"三件套"：
   `cargo test --workspace`、`cargo clippy --workspace --all-targets -- -D warnings`、
   `cargo fmt --all -- --check`。三件套只在**写者全部合并后**跑一次。
3. **证据分层**：T1 解析/自洽允许声称 measured；T2（oracle）与 T3（5090 基线）只允许
   `blocked`。任何任务不得把 blocked 门禁改成 pass，也不得手写 `baseline-*.json`。
4. **热路径**：`plan_pose`/`plan_cspace` 的零分配断言（`planner_allocation_stability.rs`）
   是硬约束；新增工作区必须在构造期分配。
5. **推送**：每个阶段结束、三件套通过后推一次 `myorigin/local_main`；中间提交只留在本地。
6. **回退**：T2 若在两次尝试内仍撞坏 ±0.02 或零分配断言，退到"新优化器作为
   `TrajOptConfig.optimizer` 的可选路径、默认仍走松弛"。**这条退路本身需要新增
   `optimizer` 枚举字段与分派（`TrajOptConfig` 现在 11 个字段、无该字段），属计划内
   API 变更，不是零成本开关**；落地时同步 §7.2.1。

---

## 3. 阶段与批次总表

| 阶段 | 批次 | 内容 | 依赖 | 量 | 状态 |
| --- | --- | --- | --- | --- | --- |
| 0 | B6 | 契约与资源安全：P0-2/4/5/6/7/9/10 | — | S–M | **完成**（`0a8c372`/`ab47802`） |
| 1 | B1 | T1 伴随 + T2 有界 L-BFGS + P0-8 | — | L | **完成**（FD/判别性/零分配全绿） |
| 1 | B2 | T7 结果契约 + T8 配置面 + P0-3 | B1 | M | **完成** |
| 1 | B3 | T3 自碰撞 + 代价管理器 | B1 | M | **完成** |
| 1 | B4 | T6 TimeOpt retiming | B1 | M | **完成** |
| 1 | B5 | T5 多 seed、T4 STATE cspace | B1、B3 | M/L | **完成**（T4 以 `cspace_state` opt-in 交付，默认关） |
| 2 | B7 | parity 分支桥接 | — | M | **完成**（`5c0121f`，D1 取默认） |
| 2 | B8 | facade 批次 A–D、MPC 范围、§17.1 纠偏 | B7 | M/项 | **完成**（薄名字/球拟合/异常映射已绑；E2-6 多帧目标已验证，multi-env MPC 记债务） |
| 3 | B9 | 证据/性能剩余 | — | M | **完成**（E3-1…10；A100 上 Python 七套测时 0 失败） |
| 4 | B10 | 清理与 panic 类 | — | S | **完成**（E4-1…8） |

并行约束：B6 内部多数可并行，但 E0-1/E0-2/E0-8 都改 `planner.rs`，须串行；E0-2 必须先于
E0-3（后者依赖 `Solver(#[from] TrajOptError)`）；E0-8 与 E1-2 都改 `trajopt.rs::validate`，
E0-8 先落地。B7 与阶段 1 可并行；B8 必须等 B7；B8 的绑定批次与 B10 不能同时改 `curobo-py`。
关键路径：**E0-2 → E0-3 → T1 → T2 → T7 → T8**；T3→T4、T6、T5 各自从 T2 分叉，T5 另需 T3。

---

## 4. 任务卡

### 阶段 0 · 契约与资源安全（可并行）

**E0-1（P0-2）`goal_query_idx` 固化契约** — S
- 现状：`curobo-graph/src/lib.rs:906-951` 只接 `env_query_idx`；注释没说明为何没有
  `goal_query_idx`（上游 `e170ad6` 只加了一层委托，Rust 无 goal 表/rollout 度量可索引）。
- 改动：`lib.rs:883-905`、`curobo-motion/src/planner.rs:991-1026` 写明单 goal 契约；
  `crates/curobo-motion/tests/feasibility_golden.rs` 增"掩码与 `plan_cspace(start,start)`
  接受度一致"的断言。
- 验收：`cargo test -p curobo-motion --test feasibility_golden`；新增断言在旧实现上也成立
  （证明是文档缺口而非行为缺口）。

**E0-2（P0-3）错误类型结构化** — M（跨 crate derive；实际与 B2 的 T7/T8 同批提交，虽编号在阶段 0）
- 现状：`planner.rs:22-42` 的 `Graph(String)`/`Solver(String)` 把 `GraphError`、
  `TrajOptError` 抹成 Debug 文本；`CostError`（`curobo-cost/src/error.rs:9-10`）缺
  `Clone, PartialEq`。
- 改动：给 `CostError` 补 derive；`TrajOptError::Cost(CostError)`；
  `MotionPlannerError::Graph(#[from] GraphError)`、`Solver(#[from] TrajOptError)`；
  删 4 处 `map_err`（`:542/:544/:721/:1057`）与 13 处 `Solver(String)`；
  测试从比对 Debug 文本改为比对结构体。
- 验收：`cargo test -p curobo-motion --test feasibility_golden`、
  `cargo test -p curobo-solver --test trajopt_golden`。

**E0-3（P0-8）失败分类** — S（与 B1 同批，因 T2 会改无解判定；依赖 E0-2）
- 现状：`planner.rs:686`、`:747` 用 `unwrap_or_else` 把畸形输入的 `TrajOptError` 变成
  `NoSolution`。
- 改动：传播 `MotionPlannerError::Solver(TrajOptError)`；`no_solution` 只留给优化器耗尽；
  `trajopt_golden.rs:229` 的字符串匹配改为结构匹配（与 E0-2 一起）。
- 验收：新增"畸形 start/goal 得到 typed 错误而非 NoSolution"的用例。

**E0-4（P0-4）网格分配可失败** — S/M
- 现状：`sphere_fit_cluster.rs` 的 `vec![false; cells]`（`:756`、`:776`）、`queue`
  （`:777`）、`centers`（`:825`）不可失败；`cells` 已被 `checked_mul` 与
  `MAX_GRID_POINTS`（`sphere_fit.rs:46`）限住（`:746-752`），最坏仍约 1.1–1.7 GB；
  `Allocation` 变体（`:301`）只有 `:882` 的 `try_reserve` 用。
- 改动：四处改 `try_reserve`/`try_new_vec`；`# Errors`（`:686-694`）显式列出 `Allocation`。
- 验收：`cargo test -p curobo-collision --test sphere_fit_cluster`，新增"先在分配前拒绝
  超大网格"与"分配失败转 typed 错误"两个用例。

**E0-5（P0-5）`DegeneratePose` 文档收敛** — S
- 现状：`scene.rs:58-70` 已说明 `validate_pose` 按构造不可失败；14 行 `add_*`/`update_*`
  的 `# Errors` 仍把 `DegeneratePose` 列为可达。
- 改动：改写这 14 行；`DegeneratePose` 只挂在原始 7 值入口（`:470-477`）上。
- 验收：`cargo test -p curobo-collision --test voxel_access`（已有 5e-7 重归一化用例）
  加一条 `validate_pose` 不可达的单元断言。

**E0-6（P0-9）容量截断** — S
- 现状：`storage.rs:217` 把索引 `as u32`，`SceneCapacity` 是无校验 `usize`，
  `Scene::new`（`scene.rs:100`）不可失败 → capacity ≥ 2³² 静默别名。
- 改动：`Scene::try_new` + 容量 ≤ `u32::MAX`；`Scene::new` 保留但对超限 `debug_assert`。
- 验收：`cargo test -p curobo-collision --test scene_golden`，新增超限返回 typed 错误。

**E0-7（P0-10）附着原子性** — S
- 现状：`attachment.rs:429-435` 先 `detach`→`install`→逐个禁用，中途失败留下半附着状态。
- 改动：先校验全部 handle（存活、类型、互不重复），再 install，最后禁用。
- 验收：`cargo test -p curobo-collision --test attachment_frame`，新增"失效 handle 不改状态"。

**E0-8（P0-7）地平线上界** — M
- 现状：`max_dt` 只校验 `finite && > 0`（`trajopt.rs:362`）；`planner.rs:562/565` 用
  `(duration/max_dt) as usize + 1` 后 `vec![0.0; max_steps*dof]`（未检查乘法），
  1024 个结果槽各持 `[1,max_steps,dof]`（`:56`、`:213`）。
- 改动：`validate` 加 `max_dt` 下界与 `max_steps` 上限；`checked_mul`；结果槽按上限分配。
- 验收：`cargo test -p curobo-motion --test planner_golden`，新增"极小 max_dt 得
  `InvalidConfig` 而非 OOM"。

**E0-9（P0-6）按环境附着** — M
- 现状：`attach_from_scene(_with_offset)` 只收 `&mut Scene`（`attachment.rs:361-437`）；
  `MultiEnvScene` 已存在（`scene.rs:769-808`），`crates/curobo-collision/tests/multi_env_golden.rs`
  已覆盖多环境场景，但 `AttachmentManager` 未接线。
- 改动：`attach_from_scene_multi(&mut MultiEnvScene, per-env handles, …, offsets)`：在 env0
  首障碍坐标系拟合一次，逐环境解析世界变换；加 `MultiEnvScene::obstacle_pose(env, handle)`。
- 验收：`cargo test -p curobo-collision --test attachment_frame` +
  `--test multi_env_golden`；新增"env0 位姿 A / env1 位姿 B ⇒ 球分别在 A、B；显式 offsets
  覆盖两者"。

## 阶段 1 · 轨迹优化（关键路径）

**E1-1（T1）knot 空间伴随** — L
- 现状：`path_cost`（`trajopt.rs:1003`）只返回标量+旗标；cspace 位置梯度在合法线性种子上
  恒为 0，场景梯度无消费者，tool pose 只在打分时算后被丢弃（`:565`、`:1082`、`:1037-1041`）；
  **没有 knot 空间梯度**。
- 改动：新增 `crates/curobo-solver/src/trajectory_objective.rs`：
  - 参数为展平 `K×D` knot；用 `complete_cubic_controls`（`curobo-trajectory/src/boundary.rs:90`）
    与 `cubic_basis` 位置行（`basis.rs:37`）做前向与转置；
  - 逐样本累加 cspace 位置、场景球（`chain_spheres`，`objective.rs:244`）、tool pose
    的 cotangent；`sphere_joint_columns`（`solver.rs:1020`）已是 `pub(crate)`，只需把
    `chain_spheres`（`objective.rs:244`）提升；
  - 实现 `curobo_optim::Objective`（`line_search.rs:32-43`），端点固定。
- 验收（T1）：`cargo test -p curobo-solver --test trajopt_golden` 增"全轨迹目标中心差分
  校验"（两连杆 + cuboid + 末端位姿权重），容差照 `objective.rs:414-418` 的
  `5e-3 + 5e-3·|fd|`（f32；repo 禁 float64 测试），不自定更紧的 1e-3。
- 风险/回退：不接线前是纯新增，无行为风险。

**E1-2（T2）接有界 L-BFGS-B** — L
- 现状：`solve_cspace`（`:542`）/`solve_cspace_values`（`:613`）用
  `relax_towards_goal`（`:950`，`alpha = 0.1·step/horizon`）。
- **隐藏工作量**：`lbfgs_b`（`scipy_quasi_newton.rs:150`，投影梯度）每次求解都会分配
  （`LbfgsHistory::new`、`vec![0.0f32; dim]`、每步 `collect`，`:150-208`）。直接接进
  `plan_pose` 热路径会撞 `planner_allocation_stability.rs:160-212` 的"1000 次预热调用
  零分配"断言，所以它不是"顺手可用"，而是必须先改造。
- 改动（两步）：
  1. 把 `lbfgs_b` 改造成工作区式（先例 `lbfgs.rs:773` `minimize_with_workspace`、
     `line_search.rs:374` 的复用工作区），或把 `Lbfgs` 扩展为有界投影；
  2. 经 `ScipyOpt::new(config, layout, lows, highs)`（`scipy_opt.rs:326`）+
     `ScipyMinimizeMethod::LbfgsB`（`:457`）接线到 `solve_cspace`，删除
     `relax_towards_goal`。
- 验收（判别性，旧实现必须失败）：
  - 起点与终点位姿不同、初始 tool-pose 残差 > 0：下降后总代价与该残差严格下降
    （今天 tool pose 不进下降，`path_cost(..., None)` 在 `:565`，此用例必失败）；
  - 起点到终点之间放一个 cuboid，线性种子必然碰撞：今天返回 `no_solution`，新实现要
    给出**成功且末态无碰撞**的路径。若优化器在该权重下达不到，记录为已知局限并保留
    断言注释，不把断言改松。
  - 回归护栏（今天已成立，不用于判别）：端点 ≤1e-6（端点由 T1 固定）、
    `dt ∈ (0, knot_dt]`（`max_dt 0.05 < knot_dt 0.1` 已成立）。
  - **必须同时绿**：`cargo test -p curobo-solver --test trajopt_golden`、
    `cargo test -p curobo-motion --test planner_golden`、
    `cargo test -p curobo-motion --test planner_allocation_stability`，以及
    `trajopt_golden.rs:273-275` 的 seed 等价断言。
- 风险：高。两次失败即走 §2.6 的回退（含 `optimizer` 字段的 API 变更）。

**E1-3（T7）结果契约** — S
- 现状：`PathMetrics` 私有（`:1120-1127`）；`SeedEvaluation`（`:83-100`）已有两个误差字段；
  `success` 无容差判据。
- 改动：扩展 `SeedEvaluation`/结果类型暴露逐项代价与末端误差；`success` 用位置 0.005、
  旋转 0.05（`solver_trajopt_cfg.py:56,59`）。
- 验收：两连杆末端误差等于解析 FK；`trajopt_golden` 更新。

**E1-4（T8）配置面与文档** — S
- 改动：`num_seeds`、独立 `knot_count`、容差、retime 开关（默认跟随上游开启，
  `solver_trajopt_cfg.py:87`）、`self_collision_weight`（与 IK cfg 的 5000 区分）；
  §7.2.1/§17 表述同步（"两组代价 / 无 knot 梯度" → 新事实）。
- 验收：`cargo doc` 无新警告；文档与代码一致。

**E1-5（T3）自碰撞 + 代价管理器** — M
- 现状：`trajopt.rs:395-424` 手搓三项代价；`RobotCostManagerCfg::build`
  （`manager_cfg.rs:156-206`）已可用；自碰撞 weight 1e4 在
  `lbfgs_bspline_trajopt.yml:45`，`0.0025` 是场景 activation（`yml:39`）。
- 改动：用管理器组装（`build` 从 `manager_cfg.rs:159` 起）；加自碰撞权重；夹具改带球模型。
  **"无球模型跳过"不是新工作**：`manager_cfg.rs` 已用 `has_spheres` /
  `enabled = !model.spheres().is_empty()` 实现，沿用即可。
- 验收：`cargo test -p curobo-cost --test manager_golden`、`cost_golden`；
  新增"碰撞种子被修复"用例；Franka 起始位姿自碰撞为 0。

**E1-6（T6）TimeOpt retiming** — M
- 现状：`TimeOptSolver` 零调用；结果走 `UniformTiming`（`:965-978`）。
- 改动：`TrajOptSolver` 持有 `Dynamics`（`curobo-kinematics/src/dynamics.rs:349`）；
  `TimeOptConfig::new(K,1,dof).with_reference(true)` → `TimeOptTiming`；dt 由动作增量与
  关节限位推导并夹在 [0.002, 0.2]（`solver_trajopt_cfg.py:72,74`）。
- 验收：`cargo test -p curobo-trajectory --test timeopt_golden` + duration 断言。

**E1-7（T5）多 seed + SeedFitter** — M
- 依赖：E1-1 的目标是单问题 `K×D`（`lbfgs.rs:773-779`），多 seed 需逐 lane 工作区或批量目
  标；`SeedFitter` 只产出 knots 与 `required_dt`（`seed_fitter.rs:876`）。
- 改动：新增种子入口，`num_seeds` 默认 1、opt-in 4；`BestTracker` 选优。
- 验收：`cargo test -p curobo-trajectory --test seed_fitter_golden` + 新增选优确定性用例。

**E1-8（T4）STATE cspace** — L
- 改动：五维权重 `[1e4,1e4,1e2,50,1e2]`、l2 `[1e3,1e4,5,0,1e4]`、activation 0.01；
  `JointStateBuffer` 的速度/加速度/jerk 与 dt 进 `StateCSpaceCost`；伴随扩展三阶导数行。
- 验收：`cargo test -p curobo-cost --test cost_golden` + 差分梯度用例。
- 风险：会改变最优解形态，放在最后。

### 阶段 2 · parity 与 API 面（等 D1）

**E2-1（B7）分支桥接** — M
- 现状：facade 28 个 `src/*.rs` 与 gap matrix（`rust/crates/curobo-py/docs/api_gap_matrix.{json,md}`）
  只在 `rust-python-api-parity`；两分支自 `e438e48` 分叉，本地侧 123 个文件、分支侧 209 个，
  **重叠 7 个**：`.github/workflows/rust-ci.yml`（分支为绑定加了 curobo-py job）、
  `collision/{lib,scene}.rs`、`motion/planner.rs`、`solver/solver.rs`、
  `trajectory/timing.rs`、`curobo-py/README.md`。
- 改动：合并（方向由 D1 决定），逐文件解冲突，`check_gap_matrix.py` 回填新公开名为
  `RUST_CAPABLE_UNBOUND`。
- 验收：合并提交 + 三件套 + 分支自带的 curobo-py job 步骤（venv 里
  `maturin develop --features python`，然后 `python rust/crates/curobo-py/tests/api_contract.py --self-test`、
  `api_contract.py`、`tests/test_*.py`）与 `check_gap_matrix.py`（脚本随分支进入
  `local_main`；`smoke.py` 在本地已存在，不代替契约测试）。

**E2-2（B8-A）薄名字绑定** — S/项
- 绑定 `check_samples_feasibility(_with_env)`、`Scene::{voxel_bounds, update_voxel_cells,
  find_by_name, validate_obstacle_pose, add_mesh, remove, add_capsule, add_cylinder}`。
- 验收：在 venv 里 `cd rust/crates/curobo-py && maturin develop --features python`，然后
  `python tests/api_contract.py` 覆盖每个新名字的 happy 与错误路径，并同步
  `api_contract_registry.json`（`cargo test -p curobo-py` 只证明 crate 能编译，不证明绑定）。

**E2-3（B8-B）球拟合句柄** — M
- `ClusterSphereFitter`/`cluster_fit_mesh` 与两个 cfg/result；两处刻意偏差做成参数。
- 验收：maturin 构建后，`api_contract.py` + `tests/test_*.py` 中有新名字的注册行；
  Franka 网格走同一资产根，覆盖率/外凸与 `sphere_fit_cluster` golden 一致；错误映射覆盖
  `Allocation`/`MeshGridTooLarge`。

**E2-4（B8-C）有状态句柄** — M/项
- `BatchMotionPlanner`、`MpcController`、`AttachmentManager`、`TimeOptSolver`。
- 验收：maturin 构建后，`api_contract.py` + `tests/test_*.py`：同一句柄连续两次规划
  （telemetry 计数不降）；容量/`Destroyed` 错误路径；不触 CUDA graph（`reset_cuda_graph`
  仍是空实现）。

**E2-5（B8-D）错误映射** — S
- `curobo-py/src/error.rs:9-16` 全压成 `PyValueError`；`planner.rs:72` 把 `status` 变
  Debug 字符串 → 配置/输入/求解三类分开，`status` 用稳定枚举名。
- 验收：maturin 构建后（`error.rs` 与 `smoke.py` 本地已有，改动落在本地文件上），逐类触发
  错误，断言异常类型与 `status` 字符串。

**E2-6（MPC 范围）** — M（**部分完成**：tool-frame 目标面已核实，multi-env 仍为债务）
- 已核实：`MpcController::update_goal_tool_poses` 接受 `GoalToolPose`，多帧目标经 IK 端点
  逐帧求值（两帧模型回归测试：断言容差 5e-2 m / 0.1 四元数分量，实测两帧 ~1e-7）；模型为多帧但 goal 只覆盖部分帧时
  返回 `MpcError::CartesianGoal`，不静默退化为第一帧。`MpcRelativeTransformTarget` 已带
  `tool_frames`，planner 侧 `update_tool_relative_transform_criteria` 可用。
- 未完成：`MpcConfig` 仍无上游 `tool_frames` 字段（不能把模型帧裁成绝对 goal 子集，也无
  每帧权重）；`MpcController` 仍单环境单 batch，`BatchMotionPlanner` 是规划专用、不产生
  控制序列。§17.1 的 `#784`/`#790` 已从 N/A 改成债务行。

### 阶段 3 · 证据与性能（B9，部分已完成）

| 项 | 内容 | 状态 |
| --- | --- | --- |
| E3-1 | CI 基线对比 workflow + 比较工具 | **完成**（3 次运行实测） |
| E3-2 | bench portable panic / `PORTABLE` 开关 / 绝对报告路径 | **完成** |
| E3-3 | `plan_pose` 适配器（`adapters/mod.rs:37-45` + `arm.rs` + `RobotEnv::tool_goal`） | 未开始 |
| E3-4 | wgpu 批测进标准 `Measurement` 行 + `CUROBO_BENCH_PORTABLE` 在报告里区分"禁用/不可用" | 未开始 |
| E3-5 | `measured/` 结果目录 + `implementation`/`probe_repeat_policy`/`host_fingerprint` 字段 + JSON Schema | 未开始 |
| E3-6 | `rust/tools/probe_python.py` + `bench_reproduce.py`（pin `f492df22…`/torch 2.7.1+cu126/warp 1.20.1） | 未开始 |
| E3-7 | CI 门禁收紧：只接受预期 blocked 集合，非预期 `Fail` 判红；`cuda_graph`/`wgpu_capabilities` 测试先 probe 再 skip | 未开始 |
| E3-8 | trajopt 迭代/分配预算（E1-2 之后） | 未开始 |
| E3-9 | README 预算漂移：finetune 25 vs `bench/config.rs:161`=6、Python 重复策略未记录；README 表格改由报告生成 | 未开始 |
| E3-10 | oracle 套件 measured（A100 授权主机；只声称计时，数值 parity 仍 blocked） | **完成**（`measured/python-f492df2-a100-0-cuda-warm.json`） |

### 阶段 4 · 清理（B10）

| 项 | 内容 |
| --- | --- |
| E4-1 | `cargo doc` 私有链接警告 |
| E4-2 | `max_batched_lanes` 与 env 语义拆分/写明 |
| E4-3 | `ObstacleHandle::index()` 语义说明 |
| E4-4 | `Storage::count()` 计入禁用项的理由 |
| E4-5 | `sphere_fit`/`sphere_fit_morphit` 的 `expect` 在近 `f32::MAX` 溢出 → typed `NonFinite` |
| E4-6 | `attachment.rs:749-760` 的 `as u32`/`triangle[i]+offset` 溢出 |
| E4-7 | `update_world` 返回 `Result` 并写明容量契约 |
| E4-8 | `SelfCollision::setup_buffers`（`collision.rs:597`）与 `batch.rs:138` 的容量上界 |

---

## 5. 依赖图

```
E0-1..E0-9 ─┐
            ├─▶ B1: E1-1(T1) ─▶ E1-2(T2)+E0-3 ─┬─▶ E1-3(T7) ─▶ E1-4(T8)
            │                               ├─▶ E1-5(T3) ─▶ E1-8(T4)
            │                               ├─▶ E1-6(T6)
            │                               └─▶ E1-7(T5)
D1 ─────────┴─▶ E2-1(B7) ─▶ E2-2..E2-5
E3-*、E4-* 与阶段 1 无耦合（E3-3/E3-4 需 E1-3 的结果字段）
```

---

## 6. 决策门

| 门 | 问题 | 默认（未答复时） | 影响 |
| --- | --- | --- | --- |
| **D1** | parity 分支是否作为主线合并 | 保持 `local_main` 为主线，E2-1 视为"合并分支到本地"；推送目标是个人 fork `myorigin`，不触上游，风险受控 | B7/B8 的位置与冲突量 |
| **D2** | Python 探针/复现脚本是否进 CI（需主机授权） | 只提交脚本，不进 CI | E3-6 的自动化程度 |
| **D3** | `/Users/liuzhenzhong/rustbuild`（75 GB）是否删除 | 保留 | 本地构建时间/磁盘 |

---

## 7. blocked 登记（不得改为 pass）

| 项 | 原因 | 解锁条件 |
| --- | --- | --- |
| G3 的 Python-oracle 数值 parity | 无授权 CUDA 主机 | 审批 A100 运行 |
| `cuda_1_5x`、`baseline_present` | 无 RTX 5090 夹具（仓库故意缺失） | 真实 5090 运行 |
| 条件 CUDA 图（waypoint） | 需 NVIDIA runner + 图捕获契约 | 同上 |
| `metal_first_1_2x` | 无 Metal 基线文件 | macOS arm64 运行 |

---

## 8. 风险登记

| 风险 | 触发信号 | 处置 |
| --- | --- | --- |
| T2 破坏现有规划质量 | `planner_golden` ±0.02 或 21/21 计数红 | 两次尝试内修；否则按 §2.6 回退为可选优化器 |
| T2 破坏零分配 | `planner_allocation_stability` 红 | 工作区构造期分配；否则回退 |
| T3 权重翻转语料成功率 | 起始位姿自碰撞非 0 | 先测起始位姿；权重按上游 1e4 但 activation 取 0.0 |
| T6 默认开启改变时长断言 | `trajopt_golden` dt 用例红 | 先加开关、默认关，再单独提交切默认 |
| B7 合并冲突 | 6 文件冲突不可机械解 | 按 D1 改为"只移植 docs+tests，重建 facade" |
| CI 波动被误读为回归 | 同一 runner 类别比值 >2 | 先看 `portable`/硬件门禁是否换了状态；必要时重跑一次 |

---

## 9. 完成定义（DoD）

一个批次"完成"需要同时满足：
1. 该批所有任务的 focused test 绿。新增测试分两类，混用会被当作"测到行为"的假证据：
   - **行为变更类**：必须在旧实现上失败（E0-3/E0-6/E0-7/E0-9/E1-2/E1-3 的判别用例）；
   - **回归护栏类**：允许在旧实现上就通过（E0-1 的契约断言、E0-4 的"分配前拒绝"、
     E0-5 的不可达断言、E0-8 的 `InvalidConfig`），它们的价值是防退化，不是证明改动生效。
2. 三件套在写者合并后的结算态全绿。
3. 相关文档同步：`ROADMAP.md` 状态列、`RUST_ARCHITECTURE.md`（若语义变化）、
   `RELEASE_NOTES.md`（若新增已知差距）、`fixtures/bench/README.md`（若基准口径变化）。
4. 没有把 blocked 门禁改成 pass，没有新增未标注的 N/A。
5. 提交已推送到 `myorigin/local_main`（阶段末尾）。

整个计划"完成"（v2 范围）还需要：T1–T8 全部落地、B7/B8 按 D1 处置、E3-3/E3-5/E3-6 完成。
`cuda_1_5x` 等三项保持 blocked 不算未完成。

---

## 10. 状态跟踪

- 本文件的"状态"列在批次完成时更新（未开始 / 进行中 / 完成 / 回退）。
- 每次状态变化同步 `ROADMAP.md` §7 的批次表，二者不得矛盾。
- 阻塞与决策变化写进 §6/§7，不散落在提交信息里。

---

## 11. 参考

- [`ROADMAP.md`](ROADMAP.md) — 证据与理由（本文件的来源）。
- `RUST_ARCHITECTURE.md` §7.2.1 / §17 / §17.1 — 语义与差距台账。
- `fixtures/bench/README.md` — 基准口径与 CI 基线对比用法。
- `.github/workflows/rust-bench-baseline.yml`、`rust/tools/compare_bench_reports.py`。
- 上游算法参考：`curobo/_src/solver/solver_trajopt.py`、
  `curobo/content/configs/task/trajopt/lbfgs_bspline_trajopt.yml`。
