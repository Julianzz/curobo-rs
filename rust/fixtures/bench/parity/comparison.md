rust:   `rust/fixtures/bench/parity/rust-parity-20.json` ({'implementation': 'rust', 'problems': 20, 'ik_success': 20, 'planning_success': 20, 'trajopt_success': 20})
python: `rust/fixtures/bench/parity/python-f492df2-a100-0-cuda.json` ({'implementation': 'python', 'problems': 20, 'ik_success': 20, 'planning_success': 20, 'trajopt_success': 20})
rust config: `{"cspace_state": false, "ik_seeds": 16, "lbfgs_iterations": 32, "max_attempts": 1, "retime": true, "return_seeds": 1, "tool_frame": "panda_hand", "trajopt_finetune_iterations": 6, "trajopt_initial_iterations": 12}`
python config: `{"ik_seeds": 16, "max_attempts": 1, "return_seeds": 1, "tool_frame": "panda_hand", "use_cuda_graph": true, "device": "cuda:0", "robot": "franka.yml"}`

| problem | fk pos m | fk quat | ik pos err (r/p) | plan pos/quat | traj pos/quat | success r/p |
| --- | --- | --- | --- | --- | --- | --- |
| local-fixture-00 | 8.76e-08 | 1.19e-07 | 6.14e-08/5.96e-08 (0.00e+00/1.22e-03) | 2.16e-04/2.61e-04 | 2.16e-04/2.61e-04 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-01 | 5.12e-08 | 4.28e-08 | 8.43e-08/6.15e-08 (0.00e+00/4.63e-04) | 7.16e-05/1.66e-04 | 7.16e-05/1.66e-04 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-02 | 7.92e-08 | 1.19e-07 | 6.02e-07/7.45e-09 (0.00e+00/1.16e-03) | 1.93e-05/9.64e-06 | 1.93e-05/9.64e-06 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-03 | 5.49e-08 | 4.47e-08 | 4.49e-08/1.20e-07 (0.00e+00/2.40e-04) | 1.07e-04/8.79e-06 | 1.07e-04/8.79e-06 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-04 | 7.80e-08 | 5.96e-08 | 6.14e-08/2.98e-08 (0.00e+00/0.00e+00) | 9.69e-05/1.07e-05 | 9.69e-05/1.07e-05 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-05 | 8.00e-08 | 1.19e-07 | 4.47e-08/6.67e-08 (0.00e+00/1.18e-03) | 1.76e-05/1.58e-05 | 1.76e-05/1.58e-05 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-06 | 5.12e-08 | 3.73e-08 | 2.99e-08/1.33e-07 (0.00e+00/3.28e-04) | 7.42e-05/8.14e-06 | 7.42e-05/8.14e-06 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-07 | 5.69e-08 | 5.96e-08 | 6.70e-08/7.45e-08 (0.00e+00/7.24e-04) | 8.00e-05/5.71e-06 | 8.00e-05/5.71e-06 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-08 | 6.73e-08 | 3.82e-08 | 9.55e-08/4.49e-08 (0.00e+00/0.00e+00) | 3.82e-05/7.38e-06 | 3.82e-05/7.38e-06 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-09 | 8.18e-08 | 5.96e-08 | 8.43e-08/1.86e-08 (0.00e+00/8.98e-04) | 5.91e-05/4.55e-06 | 5.91e-05/4.55e-06 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-10 | 5.65e-08 | 5.22e-08 | 2.33e-09/7.50e-08 (0.00e+00/0.00e+00) | 1.39e-04/2.20e-04 | 1.39e-04/2.20e-04 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-11 | 5.40e-08 | 6.33e-08 | 1.86e-09/5.97e-08 (0.00e+00/8.31e-04) | 6.75e-05/3.72e-05 | 6.75e-05/3.72e-05 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-12 | 5.78e-08 | 5.96e-08 | 7.67e-07/1.79e-07 (0.00e+00/9.71e-04) | 1.47e-05/1.14e-05 | 1.47e-05/1.14e-05 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-13 | 5.49e-08 | 1.19e-07 | 1.47e-07/2.07e-07 (0.00e+00/1.10e-03) | 7.95e-05/9.39e-06 | 7.95e-05/9.39e-06 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-14 | 6.09e-08 | 5.96e-08 | 7.40e-07/5.96e-08 (0.00e+00/1.91e-04) | 1.11e-04/4.39e-04 | 1.11e-04/4.39e-04 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-15 | 7.92e-08 | 5.96e-08 | 1.34e-07/1.52e-08 (0.00e+00/3.46e-04) | 2.28e-05/3.52e-06 | 2.28e-05/3.52e-06 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-16 | 6.73e-08 | 5.96e-08 | 6.69e-08/7.49e-08 (0.00e+00/8.27e-04) | 6.01e-05/7.44e-06 | 6.01e-05/7.44e-06 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-17 | 8.76e-08 | 1.19e-07 | 6.14e-08/5.96e-08 (0.00e+00/1.22e-03) | 2.16e-04/2.61e-04 | 2.16e-04/2.61e-04 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-18 | 5.12e-08 | 4.28e-08 | 8.43e-08/6.15e-08 (0.00e+00/4.63e-04) | 7.16e-05/1.66e-04 | 7.16e-05/1.66e-04 | 1/1 ik 1/1 plan 1/1 traj |
| local-fixture-19 | 7.92e-08 | 1.19e-07 | 6.02e-07/7.45e-09 (0.00e+00/1.16e-03) | 1.93e-05/9.64e-06 | 1.93e-05/9.64e-06 | 1/1 ik 1/1 plan 1/1 traj |

| check | worst | tolerance | verdict |
| --- | --- | --- | --- |
| fk position | 8.76e-08 | 1e-03 | ok |
| fk quaternion | 1.19e-07 | 1e-03 | ok |
| ik residual position | 6.81e-07 | 5e-03 | ok |
| ik residual rotation | 1.22e-03 | 5e-02 | ok |
| planning endpoint position | 2.16e-04 | 5e-02 | ok |
| planning endpoint quaternion | 4.39e-04 | 1e-01 | ok |
| trajopt endpoint position | 2.16e-04 | 1e-01 | ok |
| trajopt endpoint quaternion | 4.39e-04 | 2e-01 | ok |

worst: fk_pos=8.76e-08, fk_quat=1.19e-07, ik_pos=6.81e-07, ik_rot=1.22e-03, plan_pos=2.16e-04, plan_quat=4.39e-04, traj_pos=2.16e-04, traj_quat=4.39e-04
