#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Verdict for the Rust CI "Benchmark smoke" step.
#
# Usage:
#   tools/check_bench_gates.sh <cargo-exit-code> <bench-log>
#
#   <cargo-exit-code>  exit status of `cargo bench -p curobo-bench -- --test`
#   <bench-log>        file holding its combined stdout and stderr
#
# Exit status:
#   0  pass  - cargo exited 0, or cargo exited 2 on a host that legitimately
#              blocks the hardware gates (see the policy below).
#   1  fail  - any `Fail` gate, any unexpected gate name, any missing gate,
#              an unreadable log, or a cargo exit status other than 0 or 2.
#              The offending gate lines are printed.
#   2  usage error.
#
# Policy:
#   The bench harness prints one `name: Status - reason` line per gate. A `cargo
#   bench` exit of 2 is accepted only when every non-passing gate is `Blocked`
#   and the set of blocked gate names is exactly:
#
#       baseline_present cuda_1_5x portable_2x_cpu metal_first_1_2x
#
#   That is the laptop/CI-runner shape: no RTX 5090 baseline, no CUDA device,
#   no paired portable measurement, no first Metal baseline. `failures_visible`
#   must also be present and `Pass`. Everything else fails the job: a `Fail`
#   gate (for example `portable_2x_cpu` measuring slower than 2x, or
#   `failures_visible` seeing lost samples), a gate name the harness does not
#   emit, a missing gate, or a blocked set that differs from the four above.
#   Only bash, grep and awk are used.
#
# Local checks:
#   printf '%s\n' 'baseline_present: Blocked - no baseline' \
#     'cuda_1_5x: Blocked - no CUDA' 'portable_2x_cpu: Blocked - none' \
#     'metal_first_1_2x: Blocked - none' 'failures_visible: Pass - 0 failed' \
#     > /tmp/ok.log && tools/check_bench_gates.sh 2 /tmp/ok.log   # exits 0

set -uo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $0 <cargo-exit-code> <bench-log>" >&2
  exit 2
fi

code=$1
log=$2

if [ ! -r "$log" ]; then
  echo "check_bench_gates: cannot read bench log: $log" >&2
  exit 1
fi

if [ "$code" -eq 0 ]; then
  echo 'check_bench_gates: pass (cargo exit 0)'
  exit 0
fi

if [ "$code" -ne 2 ]; then
  echo "check_bench_gates: unexpected cargo exit $code" >&2
  exit 1
fi

# Every gate line the harness emits: `<gate_name>: <Pass|Fail|Blocked> - <reason>`.
gates=$(grep -E '^[A-Za-z_][A-Za-z0-9_]*: (Pass|Fail|Blocked) - ' "$log" || true)

printf '%s\n' "$gates" | awk \
  -v expected_blocked='baseline_present cuda_1_5x portable_2x_cpu metal_first_1_2x' \
  -v known_gates='baseline_present cuda_1_5x portable_2x_cpu metal_first_1_2x failures_visible' '
BEGIN {
  n_exp = split(expected_blocked, exp_names, " ")
  n_known = split(known_gates, known_names, " ")
  for (i = 1; i <= n_known; i++) seen[known_names[i]] = 0
  for (i = 1; i <= n_exp; i++) exp_set[exp_names[i]] = 1
  blocked = 0
  problems = 0
}
NF == 0 { next }
{
  line = $0
  name = line
  sub(/: .*/, "", name)
  rest = line
  sub(/^[A-Za-z_][A-Za-z0-9_]*: /, "", rest)
  status = rest
  sub(/ - .*/, "", status)

  if (!(name in seen)) {
    printf "check_bench_gates: unexpected gate: %s\n", line > "/dev/stderr"
    problems++
    next
  }
  seen[name]++
  if (seen[name] > 1) {
    printf "check_bench_gates: duplicated gate: %s\n", line > "/dev/stderr"
    problems++
  }
  if (status == "Fail") {
    printf "check_bench_gates: failing gate: %s\n", line > "/dev/stderr"
    problems++
  } else if (status == "Blocked") {
    blocked_set[name] = 1
    blocked_names[++blocked] = name
  } else if (status != "Pass") {
    printf "check_bench_gates: unrecognized status: %s\n", line > "/dev/stderr"
    problems++
  }
}
END {
  for (i = 1; i <= n_known; i++) {
    if (seen[known_names[i]] == 0) {
      printf "check_bench_gates: missing gate: %s\n", known_names[i] > "/dev/stderr"
      problems++
    }
  }
  for (i = 1; i <= blocked; i++) {
    if (!(blocked_names[i] in exp_set)) {
      printf "check_bench_gates: blocked gate outside the expected set: %s\n", blocked_names[i] > "/dev/stderr"
      problems++
    }
  }
  for (i = 1; i <= n_exp; i++) {
    if (!(exp_names[i] in blocked_set)) {
      printf "check_bench_gates: expected blocked gate is not blocked: %s\n", exp_names[i] > "/dev/stderr"
      problems++
    }
  }
  if (problems > 0) {
    printf "check_bench_gates: fail (%d problem(s))\n", problems > "/dev/stderr"
    exit 1
  }
  printf "check_bench_gates: pass (cargo exit 2, blocked: %s)\n", expected_blocked
}
'
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "check_bench_gates: bench log did not match the accepted gate set: $log" >&2
  grep -n 'benchmark blocked:' "$log" >&2 || true
  exit 1
fi
exit 0
