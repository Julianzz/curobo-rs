#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# oracle_nightly.sh - one command that reruns the manual A100 oracle.
#
# The manual oracle is two Python producers from the same checkout and the same
# interpreter:
#
#   1. probe_python.py        - the timing document (measured/ superset)
#   2. parity_python_dump.py  - the behaviour document (compare_parity.py input)
#
# This wrapper refuses before running either of them when the host cannot
# produce real numbers, and it never rewrites a number, a SHA, or a host label.
#
# Usage:
#   oracle_nightly.sh [--python PATH] [--curobo-src DIR] [--out-dir DIR]
#                     [--corpus PATH] [--device cuda:N] [--skip-parity]
#
# Exit codes:
#   0  both requested probes ran and exited 0 (and their documents were filed)
#   1  a probe ran and returned non-zero, or a produced document could not be
#      read/filed; the probe's own message is printed above the summary
#   2  usage or configuration error (bad argument, missing producer, unreadable
#      corpus, no git revision, `baseline-*.json` destination)
#   3  this host cannot produce the numbers: the interpreter cannot run, torch
#      is not importable, `torch.cuda.is_available()` is false, the requested
#      device is absent, or `curobo` is not importable from PYTHONPATH
#
# Nothing is written before the refusal check passes, and no failed or empty
# document is ever moved into --out-dir.

set -uo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)

PYTHON=${PYTHON:-python3}
CUROBO_SRC=${CUROBO_SRC:-$REPO_ROOT}
OUT_DIR=$REPO_ROOT/rust/fixtures/bench/measured
CORPUS=$REPO_ROOT/rust/fixtures/bench/corpus-subset-20.json
DEVICE=cuda:0
SKIP_PARITY=0

usage() {
  local sha7
  sha7=$(git -C "$CUROBO_SRC" rev-parse --short HEAD 2>/dev/null || echo unknown)
  cat <<EOF
oracle_nightly.sh - rerun the Python oracle (timing + behaviour) on an
authorized CUDA host and file the JSON under the measured/ contract.

Usage:
  oracle_nightly.sh [--python PATH] [--curobo-src DIR] [--out-dir DIR]
                    [--corpus PATH] [--device cuda:N] [--skip-parity]

Options:
  --python PATH       Interpreter used for both probes and for the preflight.
                      Default: \$PYTHON, else python3.
  --curobo-src DIR    curobo checkout put first on PYTHONPATH; also the source
                      of the recorded revision (git rev-parse --short HEAD).
                      Default: \$CUROBO_SRC, else this repository root ($REPO_ROOT).
  --out-dir DIR       Destination directory for the documents.
                      Default: $OUT_DIR
  --corpus PATH       Problem manifest passed to probe_python.py.
                      Default: $CORPUS
  --device cuda:N     CUDA device for both probes. Default: cuda:0
  --skip-parity       Run only the timing document (probe_python.py) and record
                      the parity stage as skipped in the summary.
  --help              Print this text and exit 0.

Pinned inputs - recorded by the producers, never adjusted by this wrapper:
  curobo  f492df22       (this --curobo-src resolves to ${sha7})
  torch   2.7.1+cu126
  warp    1.20.1
A different revision or wheel set is reported in the summary; it is not
corrected, rewritten, or averaged.

The host must be an authorized CUDA host: the probe runs real solvers on a real
GPU. On any other host this script exits 3 with the exact reason and writes
nothing. CI never commits any produced file; artifacts only.

File names (both under --out-dir):
  <impl>-<sha7>-<hw>-<backend>-<mode>.json   timing document, from the
                                            document's own backend/mode and a
                                            label derived from the nvidia-smi /
                                            torch device name plus the device
                                            index (override: CUROBO_HOST_HW)
  parity/<impl>-<sha7>-<hw>-<backend>-parity.json   behaviour document, kept
                                            out of the timing contract

Exit codes: 0 ok, 1 a probe failed or a document was unusable, 2 usage or
configuration error, 3 this host cannot produce the numbers.
EOF
}

die() {
  local code=$1
  shift
  printf 'oracle_nightly: %s\n' "$*" >&2
  exit "$code"
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --python)
      [ "$#" -ge 2 ] || die 2 "--python needs a value"
      PYTHON=$2
      shift 2
      ;;
    --curobo-src)
      [ "$#" -ge 2 ] || die 2 "--curobo-src needs a value"
      CUROBO_SRC=$2
      shift 2
      ;;
    --out-dir)
      [ "$#" -ge 2 ] || die 2 "--out-dir needs a value"
      OUT_DIR=$2
      shift 2
      ;;
    --corpus)
      [ "$#" -ge 2 ] || die 2 "--corpus needs a value"
      CORPUS=$2
      shift 2
      ;;
    --device)
      [ "$#" -ge 2 ] || die 2 "--device needs a value"
      DEVICE=$2
      shift 2
      ;;
    --skip-parity)
      SKIP_PARITY=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      die 2 "unknown argument '$1' (see --help)"
      ;;
  esac
done

case "$DEVICE" in
  cuda:[0-9]*) ;;
  *) die 2 "--device must look like cuda:N, got '$DEVICE'" ;;
esac

[ -d "$CUROBO_SRC" ] || die 2 "--curobo-src is not a directory: $CUROBO_SRC"
[ -r "$CORPUS" ] || die 2 "--corpus is not readable: $CORPUS"

PROBE=$REPO_ROOT/rust/tools/probe_python.py
[ -r "$PROBE" ] || die 2 "missing producer: $PROBE"

PARITY=$CUROBO_SRC/rust/tools/parity_python_dump.py
if [ ! -r "$PARITY" ] && [ -r "$REPO_ROOT/rust/tools/parity_python_dump.py" ]; then
  PARITY=$REPO_ROOT/rust/tools/parity_python_dump.py
fi
sha=$(git -C "$CUROBO_SRC" rev-parse --short HEAD 2>/dev/null) \
  || die 2 "cannot read a revision from $CUROBO_SRC (git rev-parse --short HEAD failed)"

printf 'oracle_nightly: python=%s\n' "$PYTHON"
printf 'oracle_nightly: curobo-src=%s (%s)\n' "$CUROBO_SRC" "$sha"
printf 'oracle_nightly: device=%s out-dir=%s\n' "$DEVICE" "$OUT_DIR"

# Refusal check. Prints one JSON object; a non-zero exit means the interpreter
# itself could not run, which is also a refusal (exit 3), not a measurement.
preflight_rc=0
preflight=$("$PYTHON" - "$CUROBO_SRC" "$DEVICE" <<'PY'
import json
import sys

src, device = sys.argv[1], sys.argv[2]
sys.path.insert(0, src)


def verdict(ok, reason="", extra=None):
    payload = {"ok": ok, "reason": reason}
    if extra:
        payload.update(extra)
    print(json.dumps(payload))
    raise SystemExit(0)


try:
    import torch
except Exception as error:  # noqa: BLE001 - the message is the product
    verdict(False, f"torch is not importable from this interpreter: {error}")

if not torch.cuda.is_available():
    verdict(False, "no CUDA device on this host (torch.cuda.is_available() is false)")

present = {f"cuda:{index}" for index in range(torch.cuda.device_count())}
if device not in present:
    verdict(False, f"device {device} not present (host has {sorted(present)})")

try:
    import curobo  # noqa: F401
except Exception as error:  # noqa: BLE001
    verdict(
        False,
        f"curobo package not importable from PYTHONPATH={src}: {error}",
    )

try:
    import warp as wp

    warp_version = getattr(wp, "__version__", "unknown")
except Exception:  # noqa: BLE001
    warp_version = "warp not installed"

verdict(
    True,
    "",
    {
        "torch": getattr(torch, "__version__", "unknown"),
        "warp": warp_version,
        "gpu": torch.cuda.get_device_name(device),
    },
)
PY
) || preflight_rc=$?

if [ "$preflight_rc" -ne 0 ] || [ -z "$preflight" ]; then
  die 3 "python interpreter '$PYTHON' could not run the preflight (exit $preflight_rc);" \
    "no document was written"
fi

case "$preflight" in
  *'"ok": false'*)
    reason=$("$PYTHON" -c 'import json,sys; print(json.loads(sys.argv[1])["reason"])' \
      "$preflight")
    die 3 "$reason"
    ;;
esac

# Configuration check, after the host refusal so an unauthorized host always
# exits 3 with the host reason rather than a "tool missing" usage error.
if [ "$SKIP_PARITY" -eq 0 ] && [ ! -r "$PARITY" ]; then
  die 2 "parity stage requested but parity_python_dump.py is not found at" \
    "$CUROBO_SRC/rust/tools/parity_python_dump.py; pass --skip-parity to produce" \
    "the timing document alone (the behaviour producer has not landed in this tree)"
fi

torch_version=$("$PYTHON" -c 'import json,sys; print(json.loads(sys.argv[1])["torch"])' "$preflight")
warp_version=$("$PYTHON" -c 'import json,sys; print(json.loads(sys.argv[1])["warp"])' "$preflight")
gpu_name=$("$PYTHON" -c 'import json,sys; print(json.loads(sys.argv[1])["gpu"])' "$preflight")
printf 'oracle_nightly: host gpu=%s torch=%s warp=%s\n' "$gpu_name" "$torch_version" "$warp_version"

# Short host label for the file name: CUROBO_HOST_HW wins, otherwise the
# nvidia-smi name when present, otherwise the torch device name. Only the
# filename is shortened; the timing document keeps its own full hardware_id.
smi_name=""
if command -v nvidia-smi >/dev/null 2>&1; then
  smi_name=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '\r')
fi

label=$("$PYTHON" - "$smi_name" "$gpu_name" "${CUROBO_HOST_HW:-}" <<'PY'
import re
import sys

smi, torch_name, override = sys.argv[1], sys.argv[2], sys.argv[3]
if override.strip():
    print(override.strip())
    raise SystemExit(0)

name = smi.strip() or torch_name.strip()
if not name:
    print("")
    raise SystemExit(0)

vendor = re.compile(r"(?i)\b(nvidia|geforce|tesla|quadro)\b")
words = [
    word
    for word in re.sub(r"[^a-z0-9]+", " ", vendor.sub(" ", name).lower()).split()
    if word
]
if not words:
    words = ["gpu"]
head = words[0]
# "NVIDIA RTX 5090" -> rtx5090; "NVIDIA A100-SXM4-80GB" -> a100.
if not re.search(r"[0-9]", head) and len(words) > 1 and words[1].isdigit():
    head = head + words[1]
print(head)
PY
)
if [ -z "$label" ]; then
  die 2 "cannot derive a hardware label from '$gpu_name'; set CUROBO_HOST_HW"
fi
hw_label="${label}-${DEVICE#cuda:}"

tmp=$(mktemp -d "${TMPDIR:-/tmp}/oracle-nightly.XXXXXX") \
  || die 2 "cannot create a temporary directory"
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT HUP INT TERM

env_prefix=(env "PYTHONPATH=${CUROBO_SRC}${PYTHONPATH:+:$PYTHONPATH}")

timing_tmp=$tmp/probe_python.json
printf 'oracle_nightly: [1/2] probe_python.py (timing)\n'
"${env_prefix[@]}" "$PYTHON" "$PROBE" \
  --out "$timing_tmp" \
  --device "$DEVICE" \
  --corpus "$CORPUS" \
  --repeats-json '{"warm": 3, "fk": 30, "ik": 10, "plan": 8}'
probe_rc=$?
if [ "$probe_rc" -ne 0 ]; then
  printf 'oracle_nightly: probe_python.py exited %s; no timing document filed\n' "$probe_rc" >&2
  exit "$probe_rc"
fi
if [ ! -s "$timing_tmp" ]; then
  die 1 "probe_python.py exited 0 but wrote no document; refusing to file it"
fi

read -r doc_impl doc_backend doc_mode < <(
  "$PYTHON" - "$timing_tmp" <<'PY'
import json
import sys

document = json.load(open(sys.argv[1], encoding="utf-8"))
print(
    document.get("implementation", "python"),
    document.get("backend", "unknown"),
    document.get("mode", "unknown"),
)
PY
)
if [ -z "${doc_backend:-}" ] || [ -z "${doc_mode:-}" ]; then
  die 1 "cannot read backend/mode from $timing_tmp; refusing to file it"
fi

timing_name="${doc_impl}-${sha}-${hw_label}-${doc_backend}-${doc_mode}.json"
case "$timing_name" in
  baseline-*) die 2 "refusing to write a baseline-* file: $timing_name" ;;
esac
timing_dest=$OUT_DIR/$timing_name
mkdir -p -- "$OUT_DIR" || die 2 "cannot create $OUT_DIR"
if [ -e "$timing_dest" ]; then
  printf 'oracle_nightly: replacing existing %s\n' "$timing_dest"
fi
mv -- "$timing_tmp" "$timing_dest" || die 1 "cannot file the timing document at $timing_dest"
printf 'oracle_nightly: wrote %s\n' "$timing_dest"

parity_dest=""
parity_status="skipped (--skip-parity)"
if [ "$SKIP_PARITY" -eq 0 ]; then
  parity_tmp=$tmp/parity_python.json
  printf 'oracle_nightly: [2/2] parity_python_dump.py (behaviour)\n'
  "${env_prefix[@]}" "$PYTHON" "$PARITY" --device "$DEVICE" --out "$parity_tmp"
  parity_rc=$?
  if [ "$parity_rc" -ne 0 ]; then
    printf 'oracle_nightly: parity_python_dump.py exited %s; no behaviour document filed\n' \
      "$parity_rc" >&2
    exit "$parity_rc"
  fi
  if [ ! -s "$parity_tmp" ]; then
    die 1 "parity_python_dump.py exited 0 but wrote no document; refusing to file it"
  fi
  read -r parity_impl parity_backend < <(
    "$PYTHON" - "$parity_tmp" <<'PY'
import json
import sys

document = json.load(open(sys.argv[1], encoding="utf-8"))
print(document.get("implementation", "python"), document.get("backend", "parity"))
PY
  )
  parity_name="${parity_impl:-python}-${sha}-${hw_label}-${parity_backend:-parity}-parity.json"
  case "$parity_name" in
    baseline-*) die 2 "refusing to write a baseline-* file: $parity_name" ;;
  esac
  parity_dir=$OUT_DIR/parity
  mkdir -p -- "$parity_dir" || die 2 "cannot create $parity_dir"
  parity_dest=$parity_dir/$parity_name
  if [ -e "$parity_dest" ]; then
    printf 'oracle_nightly: replacing existing %s\n' "$parity_dest"
  fi
  mv -- "$parity_tmp" "$parity_dest" || die 1 "cannot file the behaviour document at $parity_dest"
  printf 'oracle_nightly: wrote %s\n' "$parity_dest"
  parity_status="recorded"
fi

printf '\n==== oracle summary ====\n'
"$PYTHON" - "$timing_dest" "$parity_dest" "$parity_status" "$sha" \
  "$torch_version" "$warp_version" "$hw_label" <<'PY' || die 1 "cannot summarise the documents"
import json
import sys

timing_path, parity_path, parity_status, sha, torch_version, warp_version, hw = sys.argv[1:8]

document = json.load(open(timing_path, encoding="utf-8"))
rows = document.get("measurements") or []
failures = sum(int(row.get("failures", 0)) for row in rows)
adapters = document.get("adapters") or sorted({row.get("adapter") for row in rows})
print(f"timing: {timing_path}")
print(
    f"  implementation: {document.get('implementation')}  "
    f"rows: {len(rows)}  failed samples: {failures}  adapters: {len(adapters)}"
)
print(
    f"  host: {document.get('hardware_id')}  label: {hw}  "
    f"backend: {document.get('backend')}  mode: {document.get('mode')}  "
    f"revision: {sha}"
)
print(f"  torch: {torch_version}  warp: {warp_version}  pinned: torch 2.7.1+cu126, warp 1.20.1, curobo f492df22")
gates = document.get("gates") or []
if gates:
    rendered = "; ".join(
        f"{gate.get('name', '?')}={gate.get('status', '?')}"
        + (f" ({gate.get('reason')})" if gate.get("status") != "pass" and gate.get("reason") else "")
        for gate in gates
        if isinstance(gate, dict)
    )
    print(f"  gates: {rendered}")
else:
    print("  gates: (none recorded)")
print(f"parity: {parity_status}" + (f" -> {parity_path}" if parity_path else ""))
if parity_path:
    behaviour = json.load(open(parity_path, encoding="utf-8"))
    print(
        f"  behaviour problems: {behaviour.get('problems')}  "
        f"config: {json.dumps(behaviour.get('config'))}"
    )
verdict = "ok" if failures == 0 else "rows with failed samples"
print(f"verdict: {verdict}")
PY

exit 0
