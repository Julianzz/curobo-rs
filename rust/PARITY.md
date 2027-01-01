# Rust 端口与上游 Python 的差异（2026-01）

本文回答一个问题：**同为 cuRobo，Rust 端口与上游 Python 现在差在哪里、差多少、证据在哪。**
它不重复 [`RUST_ARCHITECTURE.md`](RUST_ARCHITECTURE.md) 的内部结构说明，也不重复
[`ROADMAP.md`](ROADMAP.md) 的排期；差异与收敛路径分别以本文和 ROADMAP 为准。

对照基准：Python `curobo f492df22`（torch 2.7.1+cu126、warp 1.20.1），Rust
`local_main`（本文写作时 `96b6cbf`）。所有数字都来自仓库内文件或可重跑命令，
标注 `blocked` 的项表示**当前无法证明**，不是"应该差不多"。

---

## 1. 口径与方法

| 层 | 证明方式 | 现状 |
| --- | --- | --- |
| **接口面** | `api_contract.py` 对 T1 面（`api_surface.json`）逐成员探测 | 已测，见 §2 |
| **行为面** | 同一语料上 FK/IK/planning/trajopt 的成功与端点残差对比 | **已测**，20/20 全通过，见 §6 |
| **数值面** | 同一输入的组件张量（FK/位姿/Jacobian/球心）逐元素比对 | **组件级已测**（§6.1，1e-5 容差内，最差 1.8e-7）；端到端轨迹逐点不做 |
| **性能面** | `curobo-bench` 与 Python 探针的毫秒中位数 | 见 §5，注意算法不同 |
| **硬件门禁** | `cuda_1_5x`、`baseline_present`、条件 CUDA 图 | **blocked** |

---

## 2. 接口面：谁有、谁没有

`api_contract.py`（2026-12-31，maturin 构建后运行）的实测覆盖：

| 指标 | 数值 | 含义 |
| --- | --- | --- |
| 模块 | **23/23**（content 1/1） | T1 列出的 Python 模块全部可导入并抽查通过 |
| 符号 | **121/125**（96.8%） | 4 个显式不支持（见下） |
| 成员 | **1732/1968**（88.0%） | 236 个显式不支持 |

236 个不支持成员按四类（`api_gap_matrix.md` 规定的唯一允许分类）：

| 类别 | 数量 | 例子 |
| --- | --- | --- |
| `CUDA_ONLY` | 11 | CUDA graph 捕获、`SplineTrajectory.interpolate` 的 CUDA 路径 |
| `OPTIONAL_DEP_BEHAVIOR` | 44 | `ViserVisualizer` 等需要可选依赖的入口 |
| `OUT_OF_SCOPE_INTERNALS` | 93 | 内部缓冲/调试面（`JointState.trim_trajectory` 等） |
| `RUST_BLOCKED_ALGORITHM` | 50 | `TNC`、`COBYQA`、`trust-constr`、`NAdam`/`RAdam`/`Adafactor` 等 |

> 台账说明：`crates/curobo-py/docs/api_gap_matrix.json` 是**计划台账**（2102 行：
> `BOUND_TESTED 419`、`RUST_CAPABLE_UNBOUND 1280`、`RUST_MISSING 325`、
> `DIVERGENT 7`、`OPTIONAL_DEP 23`、`EXPLICITLY_UNSUPPORTED 48`），由
> `api_surface.json` 生成、早于本轮绑定落地。**运行时 `api_contract` 的
> 1732/1968 才是当前事实**；台账里的 `RUST_MISSING/UNBOUND` 是待办映射，不是现状。
> 同步台账是 ROADMAP E2/P1 的未完成项。

---

## 3. 语义与算法差异（按子系统）

### 3.1 FK / 运动学
Python 与 Rust 都从同一 `franka.yml`/URDF 解析模型；差异集中在浮点后端
（CPU f32 vs CUDA f32）与工具位姿的 frame 校验。Rust 的 `GoalToolPose` 要求
goal 覆盖模型**全部** tool frame（对齐 Python `reorder_links`），不完整即 typed 拒绝。

### 3.2 IK
| 项 | Python | Rust |
| --- | --- | --- |
| 优化器 | L-BFGS（`num_iters` 必须为 `inner_iters` 的倍数） | 两阶段 L-BFGS-B（box bounds） |
| 种子 | `num_seeds`（默认 4，探针用 16） | `IkSolverCfg::num_seeds`（默认 16）+ `return_seeds` |
| 失败语义 | `None`/`success` 掩码 | `success=false` + typed 残差；畸形输入不是 IK 失败 |

### 3.3 碰撞
- 同一球体模型（`collision_sphere_buffer`/`collision_spheres`）；自碰撞 pair 表由模型构建。
- Python 的 `scene_collision_cfg` 带 `use_sweep`/`use_sweep_kernel`/`use_speed_metric`；
  Rust 的 `SceneCollisionCostCfg` 有这些旗标但**未启用**（当前按稠密采样逐点评估）。
- 激活距离：Python 场景 0.0025 / 自碰撞 0.0；Rust trajopt 默认 `collision_margin 0.01`，
  自碰撞为穿透度量（等价于激活 0）。这属于**权重与带宽容差的口径差**，会让同一路径
  在两个实现里得到不同的 cost 数值——因此 §6 只比较端点/成功率，不比较 cost。

### 3.4 规划（cspace / pose / graph）
| 项 | Python | Rust |
| --- | --- | --- |
| 尝试策略 | `max_attempts` + `enable_graph_attempt` + `finetune_attempts` | `max_attempts` + `attempt_kind`；`stop_on_success` |
| 图种子 | RRT/PRM + metrics rollout 种子评估（可直通） | RRT/PRM；无 rollout 种子直通 |
| 多环境 | `max_batched_lanes` 绑定 env 数 | lanes=1（查询并发语义，`MotionPlanner` 固定单环境） |
| 观测量 | `GraphCallTelemetry` | 同名 telemetry（`last_graph_calls/time/success`） |
| `goal_query_idx` | 有（按 goal 行选 rollout 度量） | **无**（无 goal 表/rollout 度量，索引无处可选；已在文档写明单 goal 契约） |

### 3.5 轨迹优化（差异最大）
| 项 | Python | Rust |
| --- | --- | --- |
| 优化器 | 多阶段 L-BFGS + approx-Wolfe 三尺度线搜索 + history 26 | 工作区式投影 L-BFGS-B（Armijo 回溯、history 复用） |
| 参数 | 动作控制点，多 seed 批量 | 完整控制多边形的**内部行** `(K-2)·D`；端点固定 |
| 梯度 | 自动微分/Warp kernel | knot 空间解析伴随（`cubic_basis` 前向/转置），FD 校验最差 4.8e-4 |
| 代价组 | scene(1e5, sweep+speed) + self(1e4) + cspace 五维(1e4/1e4/1e2/50/1e2 + l2) + tool pose(1e6/1e5) | 5 组：cspace 边界 + 终端关节目标(1.0) + scene(5.0) + self(1e4) + tool pose(10) |
| STATE 正则 | 默认开 | **opt-in `cspace_state`**（见下） |
| 多 seed | 默认 4 + `BestTracker` | 确定性抛物线扰动，默认 1、opt-in N；返回最优一条 |
| retiming | `enable_timeopt: True` | `retime` 默认 true（`TimeOptTiming`）；**热路径 `solve_cspace_values` 仍 uniform** |
| duration/dt | 由动作增量推导并夹在 [0.002,0.2] | retimed 路径取时间表末节点；uniform 路径取 `max_dt` |
| 权重量级 | 1e6/1e5 | 10/5（两套权重不可直接比） |

**T4 为什么默认关**：上游 l2 权重按**动作空间**导数标定；端口算的是物理导数，
平方惩罚因此带 `knot_dt^(2n)`。现在已按此推导 `w_eff[n] = w_upstream[n]·knot_dt^(2n)`
（velocity `10`、acceleration `1`、jerk `5e-6`，`state_l2_weights`），取代固定 `1e-2`：
Franka 终端关节误差从 `0.125 rad` 收到 `1.09e-3 rad`（≤0.05 通过）、自碰撞修复
`200.5 → 0` 通过，但 4b cuboid 绕障在 117 次迭代后停在 `2.42` 场景碰撞代价
（position-only 为精确 0）。因此仍以 opt-in 交付，默认 position-only 语义不变。
数字见 `RUST_ARCHITECTURE.md` §7.2/§7.2.1。

**零分配承诺**：`plan_pose` 1000 次调用 = 0 次分配；`solve_cspace_values` 200 次 = 0，
迭代 ≤ `(initial+finetune)×outer`。该承诺**仅对 `num_seeds == 1`**成立（多种子摘要会分配）。

### 3.6 MPC
Python：20 个 dataclass 字段 / 37 个构造参数、multi-env、`max_batch_size`、per-frame
权重与 tool-frame 子集。Rust：10 个字段、单环境 `MpcController` + 多环境控制器向量
`BatchMpcController`（每环境一个完整控制器，容量上限 `BATCH_MPC_CAPACITY_LIMIT = 1024`，
`step_all` 逐环境返回 `Vec<Result<MpcStatus, MpcError>>`）；多帧 `GoalToolPose`
已被逐帧验证（两帧 FK 误差 1.19e-7 m，断言容差 5e-2 m），但**没有 per-frame 权重/子集选择**，
也没有共享 lane 权重与 CUDA graph seed。multi-env 只以"每环境一个控制器"落地，不是批量求解器
（§17.1 的 `#784` 已记为已实现为控制器向量）。

### 3.7 映射 / 感知
- 映射：同一 TSDF/ESDF 语义；Rust 示例与基准用 **16×16 合成深度**，无相机/仿真器 I/O。
- 感知：Python 有 `SDFPoseDetector`（16 字段 cfg）、特征/实例通道；Rust 无，
  登记为 `OUT_OF_SCOPE_INTERNALS`（不是"缺失"）。

### 3.8 重定向 / rollout / C ABI
- 重定向：Python 是全局/局部 IK + MPC 流水线；Rust 是逐关节轴映射，台账 3 行 `DIVERGENT`。
- `curobo-rollout`：Python 导出 `RolloutBase/RolloutRobot`；Rust crate 是 6 行占位，
  语义由 `curobo-cost`/`curobo-optim` 承担（`OUT_OF_SCOPE_INTERNALS`）。
- C ABI：刻意没有，只有 artifact 契约与 PyO3。

---

## 4. 后端与硬件

| 项 | Python | Rust |
| --- | --- | --- |
| 计算后端 | CUDA（Warp kernel + CUDA graph） | `native_cpu` 参考实现；GPU 只有 CubeCL wgpu/Vulkan/Metal 批处理内核 |
| 单请求开销 | 8,671 个 kernel 事件/`plan_cspace`；eager 310.5 ms → graph 11.5 ms；空 `add_+sync` 60 µs | 无发射开销；单请求为毫秒级以下 |
| 批处理加速 | 不分层 | 32,768 状态自碰撞：CPU 191.3 ms → wgpu 0.95 ms（**200.6×**，max_abs_diff 2.3e-10，A100 Vulkan） |
| CUDA 图 | 有 | 无（条件 CUDA 图仍 blocked；`reset_cuda_graph` 在 CPU 路径重建 RRT） |

### 4.1 为什么没有 CPU-only 的对照

这里有三件事，别混在一起：

1. **Python 侧没有可用的 CPU 路径**。cuRobo 的 `DeviceCfg`、`curobolib` 内核与
   CUDA graph 执行器都以 CUDA 张量为前提；Warp 本身支持 CPU 设备，但 cuRobo 的
   内核/图执行没有为 CPU 接线。实测报错就是证据：在 CPU 上初始化会得到
   `q is not on cuda: cpu`。要做 CPU-only 对照，等于把 Python 侧的 cuRobo 也移植到
   CPU 后端——不是本仓库的范围。
2. **Rust 侧有 CPU 路径，而且它就是参考实现**：`BackendKind::NativeCpu`
   （`crates/curobo-gpu/src/backend.rs:37`，文档写明"executes kernels serially on
   the host"）。所有算法（FK/IK/碰撞/规划/trajopt/MPC/映射）在 CPU 上完整执行，
   这是 T1 证据的来源。
3. **因此对照口径只能是"Rust CPU vs Python CUDA"**，或者"批处理内核 CPU vs
   CubeCL GPU"。前者含发射开销与算法差异（§5 已标注），后者是唯一同算法对照
   （32,768 状态自碰撞 200.6×、输出差 2.3e-10）。想要 CPU-vs-CPU 的同算法对照，
   需要先有 Python CPU 实现，当前不存在。

### 4.2 为什么 CubeCL 没有替代 CUDA

CubeCL 是**可移植内核语言/运行时**（wgpu/Metal/CUDA/ROCm），不是 cuRobo 那套
CUDA 流水线的等价物。本仓库的证据：

- `cubecl-cuda` 是**声明过的依赖**（`crates/curobo-gpu/Cargo.toml:20` 的 optional
  `cuda` feature，含 `cudarc`），`BackendKind::CubeClCuda` 也在能力表里出现
  （`crates/curobo-kernels/src/catalog.rs:553`），但 **`client_for` 只有 wgpu 分支**
  （`crates/curobo-kernels/src/device.rs:91-99`），没有任何 crate 启用 `cuda` feature。
- CUDA graph 只有**契约**：`CaptureDevice` trait + `CapturedGraph`
  （`crates/curobo-gpu/src/graph.rs:252/289`），具体实现只存在于测试里的
  `PortableDevice`/`FakeDevice`；CUDA 捕获设备没有实现。
- 因此 `cuda_1_5x` 是"代码未接线 + 夹具缺失"双重 blocked，不是缺一台 5090。

为什么"不直接换"而不是"没想过"：

| 障碍 | 具体后果 |
| --- | --- |
| 运行时不完整 | 需要 CUDA client、stream/事件、显存参数与 `cudarc` 互操作；CubeCL 的 wgpu runtime 不提供 CUDA graph 捕获 |
| 内核能力差异 | Vulkan/wgpu 侧共享内存上限 48 KB（A100 探测值）远低于 CUDA 的可调上限；f32 atomic、subgroup 能力逐适配器不同（探测显示 `f32_atomic_add=true` 但 `f32_atomic_min_max=false`） |
| 库生态 | 上游 Python 依赖 cuBLAS/cuDNN/Warp 调优内核；CubeCL 内核无法直接调用这些库，换过去等于重写内核并重新调优 |
| 数值语义 | 归约顺序、原子序不同 → 与 CUDA 逐位 parity 不可能；批处理内核能证明到 2.3e-10，是因为它只比较输出校验和，不是整条流水线 |
| 门禁定义 | `cuda_1_5x` 明确要求 `cubecl_cuda` + 设备名含 5090；没有实现、没有 5090 都 blocked，A100 不能替代 |

换 CUDA 的实际路径（不是改个名字）：实现 `cubecl-cuda` client + 具体
`CaptureDevice`（stream/graph + 显存池）→ 在 5090 主机上跑 `cuda_1_5x` 契约 →
才有意义讨论"替代"。在此之前，CubeCL 的角色是**可移植批处理加速器**
（自碰撞/链式 FK 等），CPU 的角色是**参考实现**，CUDA 的角色是**上游基线**，
三者不能互相顶替。

---

## 5. 性能面（同语料、不同算法，只能读趋势）

毫秒，median of per-problem medians；Python 是新测的 A100 文件
`fixtures/bench/measured/python-f492df2-a100-0-cuda-warm.json`（七套，0 失败）。
`fixtures/bench/README.md` 已把"算法质量"（成功率与端点差异，§6/§6.1）与
"吞吐"（下表）拆成两张表；本节的毫秒只属于吞吐表：

| workload | Rust CPU x86 | Rust CPU M1 Max | Python CUDA A100 |
| --- | --- | --- | --- |
| fk | 0.006 | 0.002 | 0.195 |
| ik | 1.774 | 0.627 | 2.397 |
| collision | 0.012 | 0.005 | 未测 |
| trajopt | 0.143 | 0.081 | 12.667 |
| planning (plan_cspace) | 0.245 | 0.136 | 10.961 |
| plan_pose | 未测 | 1.50* | 12.964 |
| rrt | 未测 | 未测 | 14.033 |
| mpc | 0.006 | 0.003 | 未测 |
| mapping / mapper | 0.077 | 0.023 | 0.606 |

**不能读成"Rust 快 60×"**：① Python 单请求受发射开销支配；② 两边算法不同
（批量种子/自碰撞/retiming vs 单 seed/5 组代价）；③ 权重不同。可读出的结论只有：
**CPU 单请求不被 launch 开销拖住**，GPU 吞吐要用批处理内核比（见 §4 的 200×）。

---

## 6. 行为 parity（本轮探针）

同一 `corpus-subset-20.json`、同一 robot，Rust 与 Python 各自输出
FK 工具位姿、IK 端点/残差、planning 端点、trajopt 端点与成功标志，由
`rust/tools/compare_parity.py` 按显式容差比对：

| 检查 | 容差 |
| --- | --- |
| FK 位置 / 四元数 | 1e-3 m / 1e-3 |
| IK 残差差 | 5e-3 m / 5e-2 rad |
| planning 端点 | 5e-2 m / 0.1 rad |
| trajopt 端点 | 0.1 m / 0.2 rad |
| 成功一致性 | 逐题必须一致 |

**结果（2027-01-01，证据在 `rust/fixtures/bench/parity/`）**：20 题的成功标志两侧
完全一致（IK 20/20、planning 20/20、trajopt 20/20）；最差差异全部在容差内：

| 检查 | 最差 | 容差 | 结论 |
| --- | --- | --- | --- |
| FK 位置 / 四元数 | `8.8e-8 m` / `1.2e-7` | `1e-3` / `1e-3` | ok |
| IK 残差（位置 / 旋转） | `6.8e-7 m` / `1.22e-3 rad` | `5e-3` / `5e-2` | ok |
| planning 端点（位置 / 四元数） | `2.16e-4 m` / `4.39e-4` | `5e-2` / `1e-1` | ok |
| trajopt 端点（位置 / 四元数） | `2.16e-4 m` / `4.39e-4` | `1e-1` / `2e-1` | ok |

读法： kinematics 一致到 float32 舍入；轨迹端点的 `~0.2 mm` 是两个不同优化器
（L-BFGS-B vs 多阶段 L-BFGS）收敛到同一目标的结果，不是逐位相等。规划器配置
`always_run_trajopt`，所以两侧 planning 与 trajopt 的端点逐题相同。逐位数值 parity
（T2）仍整体 `blocked`；`rust/tools/oracle_nightly.sh` 可重复产出该结果。

### 6.1 组件级 golden（数值面的主证据）

行为面回答"同一个请求会不会成功、终点落在哪"；组件面回答"同一输入上中间量
是否一致"。后者才是"同一算法"的可证明部分，因为它绕开了优化器差异：

- **fixture**：`rust/fixtures/golden/oracle/franka_kinematics.json`，由
  `rust/tools/export_oracle_components.py` 在授权 CUDA 主机上用真实 `curobo`
  （A100-SXM4-80GB、torch 2.7.1+cu126、warp 1.20.1）导出 5 个固定构型上的
  tool pose、tool Jacobian（`[1,1,1,6,7]`，线速度在前）与 65 个碰撞球
  （`[1,1,65,4]`，含上游 `r=-100` 的 4 个填充槽）。
- **断言**：`rust/crates/curobo-kinematics/tests/oracle_components.rs`
  先断言关节顺序、tool frame、dof、球数一致，再逐元素比对；四元数按 `q/-q`
  等价比较。容差写在 fixture 的 `tolerance` 字段（每分量 `1e-5` 绝对），
  不是拟合出来的阈值。
- **实测最差误差**（Rust CPU f32 vs A100 CUDA f32）：位置 `5.96e-8`、
  四元数 `1.19e-7`、Jacobian `1.84e-7`、球心 `1.19e-7` —— 量级即 float32
  舍入，比容差低约 50×。
- **导出拒绝**：缺 `torch`/CUDA/设备/`curobo` 时导出器退出 `3` 且不写文件，
  所以无 GPU 主机不可能伪造 fixture。
- **缺口**：`robot_com` 未导出（Rust `KinematicsState` 没有该字段，已记在
  fixture 的 `notes`）；代价/梯度/插值/TimeOpt 的组件 golden 尚未导出。

---

## 7. 差异清单（按影响排序）

1. **无 CUDA 计算路径**：整条规划流水线没有 GPU 后端；只有批处理内核有 wgpu/Vulkan/Metal。
2. **数值 parity 只在组件面成立**：FK/位姿/Jacobian/球心 5 个固定构型在 1e-5
   内一致（实测 1.8e-7，§6.1）；代价/梯度/插值尚无 golden，端到端逐位不存在。
3. **轨迹代价与权重口径不同**：5 组 vs Python 5 组但量级差 5–6 个数量级，cost 不能互比。
4. **STATE 正则默认关**（有实测理由）。
5. **retiming 只作用于分配路径**；`duration` 随请求形状不同（已文档化）。
6. **多 seed 默认 1**（上游默认 4）；`num_seeds>1` 时热路径分配。
7. **multi-env MPC** 只以控制器向量落地（每环境一个 `MpcController`，上限 1024，
   无共享 lane 权重、无 CUDA graph seed）；MPC 无 per-frame 权重/子集。
8. **planning 无 rollout 种子直通**、无 `goal_query_idx`。
9. **感知 SDF 检测器 / 重定向语义 / rollout crate**：明确范围外或 `DIVERGENT`。
10. **硬件门禁**：`cuda_1_5x`、`baseline_present`、条件 CUDA 图 blocked（代码缺口，不是夹具问题）。

---

## 8. 复现

```bash
# 接口面（需要 maturin + venv）
cd rust/crates/curobo-py && maturin develop --features python
python tests/api_contract.py

# 性能面（Rust）
CUROBO_BENCH_BACKEND=cpu CUROBO_BENCH_SAMPLES=10 cargo bench -p curobo-bench -- --test
python3 rust/tools/render_bench_table.py \
  rust/fixtures/bench/measured/python-f492df2-a100-0-cuda-warm.json \
  rust/target/curobo-bench/report-native_cpu-warm.json

# 组件级 golden（§6.1）
cargo test -p curobo-kinematics --test oracle_components
# 重新导出（授权 CUDA 主机，PYTHONPATH 指向 curobo checkout）
python rust/tools/export_oracle_components.py --out franka_kinematics.json --device cuda:0

# 行为 parity
cargo run -p curobo-bench --bin parity_dump -- --out /tmp/parity_rust.json
# Python 侧在授权 CUDA 主机上（本仓库记录：A100、curobo f492df22）
python3 rust/tools/parity_python_dump.py --device cuda:0 --out /tmp/parity_python.json
python3 rust/tools/compare_parity.py /tmp/parity_rust.json /tmp/parity_python.json
```

---

## 9. 产品定位与路线（2027-01 决策）

**定位：可移植 Rust 栈优先（portable-first），CUDA 作为可选后端而非等价目标。**

这条决策的含义：

1. **性能承诺分层**：CPU 参考实现（`native_cpu`）+ wgpu/Metal 批处理内核 + 逐步把
   整条流水线内核化（逐个 kernel，配 CPU 参考容差）。**不承诺**与 CUDA 上游逐位或
   延迟逐项等价。
2. **验证以组件级 golden 为主**：Python 在授权 GPU 主机导出固定输入上的中间张量
   （FK/球心/Jacobian/代价与梯度/插值），Rust 用显式容差断言。这绕开了"优化器不同"
   这一不可消除差异，比端到端毫秒或逐点轨迹更能证明"同一算法"。
3. **行为 parity 作为补充**：同一语料的成功一致性与端点残差（§6），不是数值等价。
4. **CUDA 路径只做可选**：需要时用 `cudarc` 实现 stream/graph 与 vendor 库，
   `cubecl-cuda` 只保留为可移植内核目标；`cuda_1_5x` 在 5090 与实现到位前保持
   `blocked`，不再投入"用 CubeCL 假装替代 CUDA"。
5. **功能缺口按此优先级**：multi-env MPC 用"每 env 一个控制器 + 批量编排"
   （已按此落地 `BatchMpcController`，与 `BatchMotionPlanner` 同构，避免重写批量优化器）；
   STATE 正则改为按
   `knot_dt^(2n)` 归一，目标是与上游默认对齐；端到端表拆成"算法质量"与"吞吐"两张。
6. **运维**：A100 从手工 SSH 变为夜间任务（`oracle_nightly.sh` + 门控 workflow），
   产物进 `measured/`；算法变更用 `reference: true` 重置基线 epoch。

## 9. 文档边界

- 本文只描述**差异**；为什么这样设计见 `RUST_ARCHITECTURE.md` §2/§7.2.1。
- 尚未完成的收敛步骤与验收标准见 `EXECUTION_PLAN.md` / `ROADMAP.md`。
- 版本历史：`5c0121f`（parity 分支合并）、`bf4597c`（T5/T4）、`1741d75`（绑定）、
  `61c0aff`/`4b6016c`（T3/T6/T7/T8、门禁修正）、`96b6cbf`（A100 Python 实测）。
