#!/usr/bin/env bash
# Build one of the isolated GPU fixtures using a small verified-body store.
set -euo pipefail
tensor=$(cd -- "$(dirname -- "$0")/.." && pwd)
case "${1:-}" in
  body|bridge|stream|funded-body|funded-stream|funded-stream-wide|funded-stream-8192|funded-stream-long|live-stream|receipt-stream) fixture=$1 ;;
  *) echo "usage: $0 body|bridge|stream|funded-body|funded-stream|funded-stream-wide|funded-stream-8192|funded-stream-long|live-stream|receipt-stream output.cubin" >&2; exit 2 ;;
esac
out=${2:?supply output.cubin}
nvcc=${TENSOR_NVCC:-nvcc}  # default: nvcc on PATH; pinned/build.sh always sets TENSOR_NVCC
# TC_TERM_BUILD_GPUNETIO=0 (pinned/build.sh, the production bundle): no NVIDIA DOCA headers, neither needed nor
# checked; -DTC_GPUNETIO=0 compiles the transport without its GPUNetIO queues (net/no_gpunetio.cuh). Unset or 1: the
# pinned DOCA 3.5 headers at TENSOR_GPUNETIO_ROOT (required then), checked against scripts/gpunetio-headers.sha256.
if [[ ${TC_TERM_BUILD_GPUNETIO:-1} == 0 ]]; then
  sdk_flags=(-DTC_GPUNETIO=0)
else
  sdk=${TENSOR_GPUNETIO_ROOT:-}
  if [[ -z $sdk || ! -d $sdk ]]; then
    echo "TENSOR_GPUNETIO_ROOT must name the NVIDIA DOCA 3.5 SDK root for a GPUNetIO build (got '${sdk}');" \
      "set TC_TERM_BUILD_GPUNETIO=0 to build without DOCA, as the production bundle does" >&2
    exit 2
  fi
  (cd "$sdk" && sha256sum --check --status "$tensor/scripts/gpunetio-headers.sha256")
  sdk_flags=(-I "$sdk/opt/mellanox/doca/include" -I "$sdk/usr/include")
fi
read -ra base < "$tensor/tests/testnet/bp/c4k.flags"
flags=()
for flag in "${base[@]}"; do
  case "$flag" in -DTC_HISTORY=*|-DTC_DECISION_TIME=*|-DTC_ROUND_TIMING=*) ;; *) flags+=("$flag");; esac
done
slots=8
batch_max=32
wire_bytes=8192
if [[ $fixture == funded-body ]]; then
  fixture=body
  batch_max=2048
  wire_bytes=1048576
  flags+=(-DTC_CB_TERM_FULL_BODY=1)
fi
if [[ $fixture == live-stream || $fixture == receipt-stream ]]; then
  flags+=(-DTC_CB_TERM_LIVE_MAILBOX=1)
  if [[ ${TC_TERM_BUILD_EXTERNAL_API:-0} == 1 ]]; then
    flags+=(-DTC_CB_TERM_EXTERNAL_API=1)
    if [[ ${TC_TERM_BUILD_API_GRID_RX:-0} == 1 ]]; then
      flags+=(-DTC_CB_TERM_API_GRID_RX=1)
      if [[ ${TC_TERM_BUILD_API_WORD_PREFIX:-0} == 1 ]]; then flags+=(-DTC_CB_TERM_GRID_WORD_PREFIX=1); fi
    fi
  fi
  if [[ $fixture == receipt-stream ]]; then flags+=(-DTC_CB_TERM_LIVE_RECEIPTS=1); fi
  if [[ ${TC_TERM_BUILD_GRID_HEADER_PLAN:-0} == 1 ]]; then flags+=(-DTC_CB_TERM_GRID_HEADER_PLAN=1); fi
  if [[ ${TC_TERM_BUILD_GRID_RETAINED_STAGE:-0} == 1 ]]; then flags+=(-DTC_CB_TERM_GRID_RETAINED_STAGE=1); fi
  if [[ ${TC_TERM_BUILD_TAP1_RX:-0} == 1 ]]; then flags+=(-DTC_CB_TERM_TAP1_RX=1); fi
  if [[ ${TC_TERM_BUILD_REUSE_PREPARE:-0} == 1 ]]; then flags+=(-DTC_CB_TERM_REUSE_VERIFIED_PREPARE=1); fi
  if [[ ${TC_TERM_BUILD_REUSE_PROPOSAL:-0} == 1 ]]; then flags+=(-DTC_CB_TERM_REUSE_VERIFIED_PROPOSAL=1); fi
  if [[ ${TC_TERM_BUILD_FLIGHT:-8} != 8 ]]; then
    flight=${TC_TERM_BUILD_FLIGHT}
    [[ $flight =~ ^([1-9]|1[01])$ ]] || { echo 'rolling flight exceeds the single-datagram proof capacity' >&2; exit 2; }
    flags+=("-DTC_CB_TERM_STREAM_FLIGHT=$flight")
  fi
  if [[ ${TC_TERM_BUILD_EAGER_EXEC:-0} == 1 ]]; then flags+=(-DTC_CB_TERM_EAGER_EXEC=1); fi
  if [[ ${TC_TERM_BUILD_BATCH_BODY_VERIFY:-0} == 1 ]]; then flags+=(-DTC_CB_TERM_BATCH_BODY_VERIFY=1); fi
  if [[ ${TC_TERM_BUILD_WARP_COLLECTOR:-0} == 1 ]]; then flags+=(-DTC_CB_TERM_WARP_COLLECTOR=1); fi
  if [[ ${TC_TERM_BUILD_LONG_CORPUS:-0} == 1 ]]; then flags+=(-DTC_CB_TERM_LONG_CORPUS=1); fi
  if [[ ${TC_TERM_BUILD_EXTENDED_CORPUS:-0} == 1 ]]; then flags+=(-DTC_CB_TERM_EXTENDED_CORPUS=1); fi
  if [[ ${TC_TERM_BUILD_EXEC_SPILL:-0} == 1 ]]; then flags+=(-DTC_CB_TERM_DURABLE_EXEC_SPILL=1); fi
  case ${TC_TERM_BUILD_EXEC_WIDTH:-2048} in
    2048) fixture=funded-stream ;;
    4096) fixture=funded-stream-wide; flags+=(-DTC_CB_TERM_LIVE_RECORDS=4096) ;;
    8192) fixture=funded-stream-8192; flags+=(-DTC_CB_TERM_LIVE_RECORDS=8192) ;;
    *) echo 'live execution width must be 2048, 4096 or 8192' >&2; exit 2 ;;
  esac
fi
if [[ $fixture == funded-stream-long ]]; then
  flags+=(-DTC_CB_TERM_LONG_CORPUS=1)
  fixture=funded-stream
fi
if [[ $fixture == funded-stream || $fixture == funded-stream-wide || $fixture == funded-stream-8192 ]]; then
  slots=16
  batch_max=2048
  wire_bytes=1048576
  case "$fixture" in
    funded-stream-wide) batch_max=4096 ;;
    funded-stream-8192) batch_max=8192; wire_bytes=2097152 ;;
  esac
  fixture=bridge
  slots=16
  flags+=(-DTC_CB_TERM_STREAM_FIXTURE=1 -DTC_CB_TERM_FUNDED_STREAM=1 -DTC_CBC_SLOTS=8 -DTC_CBC_ARCH=8)
fi
if [[ $fixture == stream ]]; then
  fixture=bridge
  slots=128
  flags+=(-DTC_CB_TERM_STREAM_FIXTURE=1)
fi
flags+=(-DTC_HISTORY=32 "-DTC_BATCH_MAX=$batch_max" "-DTC_BATCH_WIRE_BYTES=$wire_bytes" "-DTC_BATCH_WIRE_SLOTS=$slots"
  -DTC_BATCH_PATH=1 -DTC_BATCH_POOL=1 -DTC_BATCH_WIRE=1 -DTC_BATCH_RECEIPTS=1
  -DTC_BATCH_EXEC=1 -DTC_CORE_B=1 -DTC_CORE_B_AVAIL=1)
exec "$nvcc" -cubin -arch=sm_80 -std=c++17 -O2 -Xptxas=-O1 "${sdk_flags[@]}" \
  "${flags[@]}" "$tensor/crates/tensor-gpu/kernels/protocol/core_b_term_${fixture}_selftest.cu" -o "$out"
