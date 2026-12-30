# cuRobo Rust 端口 · 后续改进计划

状态基线：`local_main` @ `7bcbf14`（官方 `origin/main` 已合并至 `6ff3042`；本节对应
`RUST_ARCHITECTURE.md` §17 的已知差距与 §7.2.1 的轨迹优化差异说明）。

优先级：**P0 正确性/契约 → P1 parity/API → P2 性能与证据 → P3 工程清理**。
每项独立提交，P0 每项必须带 focused test，并在结算态跑
`cargo test --workspace`、`cargo clippy --workspace --all-targets -- -D warnings`、
`cargo fmt --all -- --check`。

## P0 · 正确性与契约

### P0-1 轨迹优化升级为梯度型优化（当前最大的行为差距）
- **现状**：`TrajOptSolver::solve_cspace` 是线性种子 + `alpha = 0.1·step/horizon`
  松弛；`path_cost` 已算 c-space/力矩/场景球梯度但未使用；`TimeOptSolver` 未被调用；
  代价只有 c-space、tool-pose、scene collision 三组。
- **动作**（全部在 `crates/curobo-solver` 与 `crates/curobo-trajectory` 内）：
  1. 用 `path_cost` 的梯度接 `curobo-optim` 的 L-BFGS 线搜索，替换 `relax_towards_goal`；
  2. 把 `SelfCollision`、`Bounds` 接进代价栈，权重从
     `curobo/content/configs/task/trajopt/lbfgs_bspline_trajopt.yml` 映射；
  3. 用 `SeedFitter` + `TimeOptSolver` 产出 `TimeOptTiming`，对齐 retiming。
- **验收**：新增"代价单调下降 + 收敛到目标 + 无碰撞"的解析测试；franka 20 题语料
  100% 成功且末端误差不劣于现状；更新 §7.2.1 与 §17 中"三组代价/启发式松弛"的表述。
- **阻塞**：轨迹质量与上游的数值 parity 仍属 Tier 2（A100 oracle），见 P2-9。

### P0-2 `#773` 的 `goal_query_idx` 未移植
- `BidirectionalRrt::check_samples_feasibility` 与 `MotionPlanner` 变体增加
  `goal_query_idx: Option<&[usize]>`，或在文档中把"单 goal 查询"固化为契约并加测试。

### P0-3 `MotionPlannerError::Graph(String)` 丢失结构
- 改为持 `GraphError` 的变体；`feasibility_golden` 从匹配 Debug 文本改为匹配结构。

### P0-4 大网格分配不可失败
- `cluster_fit_mesh` 的 `vec![false; cells]`、增长中的 `centers` 改用 `try_reserve`
  或下调 `MAX_GRID_POINTS`；失败转 `ClusterFitError::Allocation`。

### P0-5 `DegeneratePose` 的文档与守卫收敛
- 已校验的 `Se3` 不可能携带退化四元数：把 `add_*`/`update_*` 的 `# Errors` 改成
  "仅 `validate_obstacle_pose` 的原始 7 值入口可触发"，或移除死守卫。

### P0-6 按环境的附着 offset
- 上游 `#812` 用 `Pose.from_batch_list` 每环境解析 offset；`AttachmentManager` 目前只
  接受一个 `&mut Scene`。提供 `MultiEnvScene` 入口或 per-env offset 列表。

## P1 · parity 与 API 面

### P1-7 `curobo-py` facade 补齐新公开名
- 绑定 `ClusterSphereFitter`/`cluster_fit_mesh`、`MotionPlanner::check_samples_feasibility
  (_with_env)`、`Scene::voxel_bounds/update_voxel_cells/find_by_name/validate_obstacle_pose`。
- 与 `rust-python-api-parity` 分支合并时同步 gap matrix 与 contract 测试；
  UNSUPPORTED 登记只允许四类理由。

### P1-8 上游同步流程化
- 每次 `origin/main` 前进：`git merge` → 列出 Python 侧改动 → 逐条判定 Rust 语义
  （**已移植 / N/A 理由 / 债务**）→ 更新 §17.1 表与 golden baseline SHA。
- 把"§17.1 一行一提交"作为固定动作；`N/A` 必须写理由，不得留空。

## P2 · 性能与证据

### P2-9 Tier 2 oracle 固化（把人工 SSH 变成可重复脚本）
- 本轮已验证：8×A100-SXM4 主机上 `curobo f492df22` + torch 2.7.1+cu126 + warp 1.20.1
  可跑通 5 套 suite。把环境准备（rsync、独立 Rust 1.95 分发包、rsproxy 镜像、oracle
  venv）、suite 运行、结果回收写成脚本，记录 SHA 与硬件指纹。
- 目标：`python_oracle` 的 5 套从 `blocked` 变为 `measured`（不声称性能 SLA）。
- 注意：主机访问需显式授权；不要在仓库里提交 SSH 主机/用户明文。

### P2-10 单请求延迟
- 现状已有 `constructed_solvers = 1`、`reused_calls` 递增的证据；补一条 allocation
  回归基准（`plan_pose`/`plan_cspace` 热路径零分配），并在 P0-1 完成后给 trajopt 设
  耗时预算。

### P2-11 批量加速路线
- `cubecl-wgpu`（Vulkan）已在 A100 实测：32,768 状态自碰撞 191.3 ms → 0.95 ms
  （200.6×，输出差 2.3e-10）；能力探针确认 `NVIDIA A100-SXM4-80GB (cubecl-wgpu, vulkan)`。
- 待办：把该路线纳入常规基准产物；CUDA graph 契约继续需要 NVIDIA runner，否则记录
  `blocked`（当前纪律：不伪造 PASS）。

### P2-12 性能对比可复现
- 把本轮对比脚本（Python 探针 + bench 环境变量 + 两列口径说明）收进 `rust/tools/`，
  使 `fixtures/bench/README.md` 的表可一键复现；F3 证据保留在 `fixtures/bench/` 的
  基线 schema 内，不新增临时产物。

## P3 · 工程清理

- **P3-13** `cargo doc` 的私有链接警告（`Cuboid::validate` 等）改为指向公开项或去掉链接。
- **P3-14** 图配置的 `max_batched_lanes` 兼任环境上界：拆出独立 env 上界，或在文档
  明确"lanes == envs"。
- **P3-15** `ObstacleHandle::index()` 语义说明：Rust 复用最低空槽，Python 追加
  `current_count`，两者索引不保证一致（handle 是唯一身份）。
- **P3-16** `Storage::count()` 计入禁用项的理由写进文档（与 Python 容量语义对齐）。

## 节奏与验收

| 阶段 | 内容 | 门禁 |
| --- | --- | --- |
| 第一轮 | P0-1 ～ P0-6 | focused tests + 全量三件套；P0-1 需一次 oracle 评审 |
| 第二轮 | P1-7、P1-8 | facade contract 测试 + gap matrix 同步 |
| 第三轮 | P2-9 ～ P2-12 | 远程 suite 证据落盘；无 SSH 明文；blocked 如实记录 |
| 收尾 | P3 | 仅文档/警告清理，无行为变更 |

不可解决的既定限制（不作为待办）：端口没有 CUDA 计算路径（`native_cpu` 为参考实现，
GPU 加速走 CubeCL wgpu/Vulkan）；`cuda_1_5x`、`baseline_present` 需要 RTX 5090 基线
夹具，当前 `blocked`。
