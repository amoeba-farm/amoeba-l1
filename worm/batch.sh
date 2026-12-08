#!/usr/bin/env bash
# batch.sh OUT RUN...: the worm's on-versus-off runs on one rig, one service.py at a time (harness only;
# tensor/release/docs/worm.md). A RUN is NAME:BUNDLE:MODE with MODE
#   none      no worm (dryrun.py --no-worm)
#   worm      house worm #0 on chain (--house-worm-chain)
#   proposed  the same with TC_TERM_WORM_PROPOSED=1 (a -DTC_WORM_PROPOSED=1 sink)
# Each run: a fresh state dir (keys reused), wait for the term to open, dryrun.py 60 s, stop. Results:
# OUT/NAME.json (dryrun.py's line), OUT/NAME.log (the service log), OUT/index.txt. Environment: CB (the cb
# test dir), WORM_OUT (libworm.so, house0.model), TRAFFIC_FALCON_LIB, SECONDS_WINDOW (60), DRY_ARGS (more dryrun.py arguments).
set -u
out=${1:?OUT}; shift
mkdir -p "$out"; out=$(cd "$out" && pwd)
cb=${CB:?CB}; wo=${WORM_OUT:?WORM_OUT}; window=${SECONDS_WINDOW:-60}
here=$(cd -- "$(dirname -- "$0")" && pwd)
keys=${KEY_CACHE:-}
stop_all() {
  local pid=$1
  [[ -n $pid ]] && kill "$pid" 2>/dev/null
  for _ in $(seq 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  local left
  left=$(ps -eo pid,args | awk '/service\.py|cb_term_bridge_process_gpu|cb-term-api|cb_live_term_gpu/ && !/awk/ {print $1}')
  [[ -n $left ]] && kill -9 $left 2>/dev/null
  sleep 3
}
for run in "$@"; do
  IFS=: read -r name bundle mode <<< "$run"
  state=$out/state-$name; rm -rf "$state"; mkdir -p "$state"
  [[ -n $keys && -d $keys ]] && cp -a "$keys" "$state/key-cache"
  extra=(); flag=(--no-worm); envs=()
  if [[ $mode != none ]]; then
    extra=(--house-worm 99999 --house-worm-chain --worm-lib "$wo/libworm.so" --worm-model "$wo/house0.model"); flag=()
  fi
  [[ $mode == proposed ]] && envs=(TC_TERM_WORM_PROPOSED=1)
  t0=$(date +%s)
  (cd "$cb/service" && env "${envs[@]}" nohup python3 -B service.py --state-dir "$state" --http 127.0.0.1:4590 \
     --market "RAMX=1:$bundle:0,0,0,0:9311" --accounts 100000 --settle-positions --spares 400 "${extra[@]}" \
     > "$out/$name.log" 2>&1 < /dev/null & echo $! > "$out/$name.pid")
  pid=$(cat "$out/$name.pid")
  until grep -q '"term-open"\|Traceback' "$out/$name.log" || ! kill -0 "$pid" 2>/dev/null; do sleep 5; done
  if grep -q '"term-open"' "$out/$name.log"; then
    timeout 900 python3 -B "$here/dryrun.py" "$state" "$window" "${flag[@]}" ${DRY_ARGS:-} > "$out/$name.json" 2> "$out/$name.err"
  else
    echo '{"error": "the term did not open"}' > "$out/$name.json"
  fi
  mismatches=$(grep -c outcome-mismatch "$out/$name.log")
  stop_all "$pid"
  keys=$state/key-cache
  echo "$name $mode $(( $(date +%s) - t0 ))s mismatches=$mismatches $(cut -c1-400 "$out/$name.json")" >> "$out/index.txt"
done
echo "BATCH DONE" >> "$out/index.txt"
