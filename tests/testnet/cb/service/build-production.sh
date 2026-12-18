#!/bin/bash
# The production bundle (docs/building.md): harden/build-sparse-arrival.sh
# with exactly the build switches of profiles/production.json, every artifact compiled (no reuse), then
# OUT/production.json naming the profile, those switches and the source, which service.py --profile production
# requires beside an unchanged SHA256SUMS.
#   bash build-production.sh NEW_OUTPUT_DIRECTORY [SOURCE_LABEL] [PROFILE]
# PROFILE (default production) names profiles/PROFILE.json: e.g. production-credit (its build switches set TC_CREDIT=1,
# docs/markets.md); OUT/PROFILE.json is then the marker service.py --profile PROFILE requires.
#   e.g. bash build-production.sh OUT/bundle-prod "<commit>"
# PINNED_SPLIT_COMPILE (nvcc --split-compile) and TC_CUDA_ARCH (the cards' SASS target, default sm_86; sm_89 for RTX
# 40-series) are the caller settings kept: they change build time and the cards it runs on, not the code.
set -euo pipefail
out=${1:?usage: build-production.sh NEW_OUTPUT_DIRECTORY [SOURCE_LABEL] [PROFILE]}
label=${2:-unknown}
name=${3:-production}
[[ $name =~ ^[a-z0-9-]+$ ]] || { echo "PROFILE is a profile's file name under profiles/ (e.g. production-credit)" >&2; exit 2; }
here=$(cd -- "$(dirname -- "$0")" && pwd)
cb=$(cd -- "$here/.." && pwd)
# The six-market layout uses ordinary spot. The explicit spot-compact benchmark
# variant adds compact signing frames and records them under its own marker.
profile=$here/profiles/$name.json
if [[ $name == production-credit-vm-spot-compact ]]; then
  profile=$here/profiles/production-credit-vm-spot.json
fi
[[ -f $profile ]] || { echo "no profile $profile" >&2; exit 2; }
split=${PINNED_SPLIT_COMPILE:-}
arch=${TC_CUDA_ARCH:-}  # the cards' SASS target (pinned/build.sh TC_CUDA_ARCH): which cards, not which code
# Nothing from the caller picks code: drop every switch build-sparse-arrival.sh or pinned/build.sh would read.
for v in $(compgen -e); do
  case $v in
    TC_*|PINNED_*|EXTRA_ORDERING_DEFINES|EXTRA_SINK_FLAGS|SINK_EXTRA_*|EXPECT) unset "$v" ;;
  esac
done
eval "$(python3 -I - "$profile" <<'PY'
import json, shlex, sys
for k, v in json.load(open(sys.argv[1]))['build'].items():
    print(f'export {k}={shlex.quote(v)}')
PY
)"
[[ $name != production-credit-vm-spot-compact ]] || export TC_COMPACT_STACK=1
[[ -n $split ]] && export PINNED_SPLIT_COMPILE=$split
[[ -n $arch ]] && export TC_CUDA_ARCH=$arch
# No NVIDIA DOCA: pinned/build.sh compiles both cubins with -DTC_GPUNETIO=0 (PINNED_GPUNETIO, dropped above, is never set).
export TENSOR_CUDA_HOME=${TENSOR_CUDA_HOME:-/workspace/cuda-12.9}
bash "$cb/harden/build-sparse-arrival.sh" "$out"
python3 -I - "$profile" "$out" "$label" "${arch:-sm_86}" "$name" <<'PY'
import hashlib, json, os, sys, time
from pathlib import Path
profile, out, label, arch = json.load(open(sys.argv[1])), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
name = sys.argv[5]
if 'TC_COMPACT_STACK' in os.environ:
    profile['build']['TC_COMPACT_STACK'] = os.environ['TC_COMPACT_STACK']
marker = dict(profile=name, build=profile['build'], source=label, cuda_arch=arch,
              built=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              sha256sums=hashlib.sha256((out / 'SHA256SUMS').read_bytes()).hexdigest())
(out / f'{name}.json').write_text(json.dumps(marker, indent=1) + '\n')
print(json.dumps(marker))
PY
