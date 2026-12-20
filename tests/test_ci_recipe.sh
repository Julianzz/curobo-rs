#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Local recipe for the curobo-py CI job: PYTHON=... MATURIN=... bash tests/test_ci_recipe.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "python executable not found: $PYTHON" >&2
  exit 1
fi
PYTHON="$(command -v "$PYTHON")"
PYTHON_PREFIX="$("$PYTHON" -c 'import sys; print(sys.prefix)')"
PYTHON_IS_VENV="$("$PYTHON" -c 'import sys; print(int(sys.prefix != sys.base_prefix))')"
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER
if [ "$PYTHON_IS_VENV" = "1" ]; then
  export VIRTUAL_ENV="$PYTHON_PREFIX"
else
  unset VIRTUAL_ENV
fi
export PYO3_PYTHON="${PYO3_PYTHON:-$PYTHON}"
export PYTHONDONTWRITEBYTECODE=1

MATURIN="${MATURIN:-}"
if [ -z "$MATURIN" ]; then
  if [ -x "$PYTHON_PREFIX/bin/maturin" ]; then
    MATURIN="$PYTHON_PREFIX/bin/maturin"
  elif command -v maturin >/dev/null 2>&1; then
    MATURIN="$(command -v maturin)"
  else
    echo "maturin executable not found; set MATURIN" >&2
    exit 1
  fi
fi
if ! command -v "$MATURIN" >/dev/null 2>&1; then
  echo "maturin executable not found: $MATURIN" >&2
  exit 1
fi

run() {
  echo "+ $*"
  "$@"
}

YAML_FILE=".github/workflows/rust-ci.yml"

structural_yaml_check() {
  local yaml="$1" job
  grep -q '^name: Rust CI$' "$yaml"
  grep -q '^jobs:$' "$yaml"
  for job in static linux-wgpu metal-runner-gate metal cuda-runner-gate cuda curobo-py; do
    grep -q "^  ${job}:" "$yaml" || {
      echo "missing job in workflow: $job" >&2
      return 1
    }
  done
  local job_block
  job_block="$(sed -n '/^  curobo-py:/,$p' "$yaml")"
  grep -q 'runs-on: ubuntu-latest' <<< "$job_block"
  grep -q 'maturin develop --features python' <<< "$job_block"
  grep -q 'api_contract.py --self-test' <<< "$job_block"
  grep -q 'api_contract.py$' <<< "$job_block"
  grep -q 'tests/test_\*.py' <<< "$job_block"
  grep -q 'maturin build -m rust/crates/curobo-py/Cargo.toml' <<< "$job_block"
  grep -q 'yaml.safe_load' <<< "$job_block"
}

if [ ! -f "$YAML_FILE" ]; then
  echo "workflow YAML not found: $YAML_FILE" >&2
  exit 1
fi
YAML_PARSE_CMD="$PYTHON -c \"import yaml; yaml.safe_load(open('.github/workflows/rust-ci.yml'))\""
if "$PYTHON" -c "import yaml" >/dev/null 2>&1; then
  echo "+ $YAML_PARSE_CMD"
  "$PYTHON" -c "import yaml; yaml.safe_load(open('.github/workflows/rust-ci.yml'))"
  echo "YAML_PARSE=pass"
else
  echo "YAML_PARSE=blocked: PyYAML is not installed in $PYTHON"
  echo "YAML_PARSE_BLOCKED_COMMAND=$YAML_PARSE_CMD"
  structural_yaml_check "$YAML_FILE"
  echo "YAML_STRUCTURAL_CHECK=pass"
fi

echo "+ cd rust/crates/curobo-py && $MATURIN develop --features python"
(cd rust/crates/curobo-py && "$MATURIN" develop --features python)

run "$PYTHON" rust/crates/curobo-py/tests/api_contract.py --self-test
run "$PYTHON" rust/crates/curobo-py/tests/api_contract.py

count=0
for test_file in rust/crates/curobo-py/tests/test_*.py; do
  [ -f "$test_file" ] || continue
  if [ "$(basename "$test_file")" = "test_wheel_install.py" ]; then
    echo "SKIP test_wheel_install.py (covered by clean-wheel import check)"
    continue
  fi
  run "$PYTHON" "$test_file"
  count=$((count + 1))
done
if [ "$count" -eq 0 ]; then
  echo "no Python unittest suites found" >&2
  exit 1
fi
echo "UNITTEST_SUITES_PASS=$count"

WHEEL_TMP="$(mktemp -d "${TMPDIR:-/tmp}/curobo-py-ci-recipe.XXXXXX")"
trap 'rm -rf "$WHEEL_TMP"' EXIT
WHEEL_DIR="$WHEEL_TMP/wheels"
WHEEL_VENV="$WHEEL_TMP/venv"
mkdir -p "$WHEEL_DIR"
run "$MATURIN" build -m rust/crates/curobo-py/Cargo.toml --out "$WHEEL_DIR"
wheel_count=0
wheel_path=""
for candidate in "$WHEEL_DIR"/curobo_py-*.whl; do
  [ -f "$candidate" ] || continue
  wheel_path="$candidate"
  wheel_count=$((wheel_count + 1))
done
if [ "$wheel_count" -ne 1 ]; then
  echo "expected one curobo_py wheel, found $wheel_count" >&2
  exit 1
fi
run "$PYTHON" -m venv "$WHEEL_VENV"
run "$WHEEL_VENV/bin/python" -m pip install --disable-pip-version-check --quiet --upgrade pip
run "$WHEEL_VENV/bin/python" -m pip install --disable-pip-version-check --quiet "$wheel_path"
echo "+ clean-wheel import check"
(cd "$WHEEL_TMP" && env -u PYTHONPATH -u CUROBO_CONTENT_ROOT "$WHEEL_VENV/bin/python" -c "import curobo_py, curobo_py._native, curobo_py.kinematics, importlib.metadata; assert importlib.metadata.version('curobo-py') == curobo_py.__version__; print('CUROBO_PY_CLEAN_WHEEL_IMPORT_OK', curobo_py.__version__, curobo_py.__file__)")
