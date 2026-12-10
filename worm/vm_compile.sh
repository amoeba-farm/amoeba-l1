#!/usr/bin/env bash
# vm_compile.sh OUT [sink|ordering|both]: compile this checkout's pinned cubins with Worm VM v2 on (TC_WORM_VM=1), with
# exactly the defines and entries harden/build-sparse-arrival.sh gives them, through pinned/build.sh's own targets
# (EXPECT=none; TC_CUDA_ARCH, default sm_89: an RTX 4080 SUPER). Compile evidence only: nothing runs. Environment as
# for a build (TC_TRAFFIC_ROOTS, TC_CREDIT, ...). Needs nvcc (TENSOR_CUDA_HOME) and the DOCA headers. A cubin build
# takes minutes and gigabytes (pinned/README.md: sink about 6.5 minutes and 3.3 GB, ordering 9.5 and 2.3).
set -euo pipefail
out=${1:?OUT}; what=${2:-both}
here=$(cd -- "$(dirname -- "$0")/.." && pwd)            # tensor/
mkdir -p "$out"; out=$(cd "$out" && pwd)
stub=$out/stub
rm -rf "$stub"; mkdir -p "$stub/harden" "$stub/pinned" "$stub/traffic"
cp "$here/tests/testnet/cb/harden/build-sparse-arrival.sh" "$stub/harden/"
cp "$here/tests/testnet/cb/traffic/arrival-mixed-profile.json" "$stub/traffic/"
cp "$here/tests/testnet/cb/pinned/sink-original-nvcc-arguments.json" "$stub/pinned/"
cat > "$stub/pinned/build.sh" <<'STUB'
#!/usr/bin/env bash
{ printf 'PINNED_ORDERING_DEFINES=%q\n' "${PINNED_ORDERING_DEFINES:-}"
  printf 'SINK_EXTRA_FLAGS=%q\n' "${SINK_EXTRA_FLAGS:-}"
  printf 'SINK_EXTRA_ENTRIES=%q\n' "${SINK_EXTRA_ENTRIES:-}"; } > "$VM_OUT/env.sh"
exit 0
STUB
TC_WORM_VM=1 VM_OUT=$out EXPECT=none bash "$stub/harden/build-sparse-arrival.sh" "$out/unused" > "$out/capture.log" 2>&1 || true
[[ -s $out/env.sh ]] || { echo "could not capture the build's defines (see $out/capture.log)" >&2; exit 1; }
# shellcheck disable=SC1091
source "$out/env.sh"
[[ " $SINK_EXTRA_FLAGS " == *" -DTC_WORM_VM=1 "* && " $PINNED_ORDERING_DEFINES " == *" -DTC_WORM_VM=1 "* ]] ||
  { echo "TC_WORM_VM=1 did not reach both cubins" >&2; exit 1; }
export PINNED_ORDERING_DEFINES SINK_EXTRA_FLAGS SINK_EXTRA_ENTRIES
export EXPECT=none TC_CUDA_ARCH=${TC_CUDA_ARCH:-sm_89} PINNED_PLAIN_NVCC=1
for t in sink ordering; do
  [[ $what == both || $what == "$t" ]] || continue
  rm -rf "$out/$t"
  start=$(date +%s)
  if bash "$here/tests/testnet/cb/pinned/build.sh" "$out/$t" "$t" > "$out/$t.log" 2>&1; then
    printf '{"vm_compile":{"target":"%s","arch":"%s","ok":true,"seconds":%s}}\n' "$t" "$TC_CUDA_ARCH" "$(( $(date +%s) - start ))"
  else
    printf '{"vm_compile":{"target":"%s","arch":"%s","ok":false,"log":"%s"}}\n' "$t" "$TC_CUDA_ARCH" "$out/$t.log"
  fi
done
