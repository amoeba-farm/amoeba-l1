#!/bin/bash
# Service mode on the first host (docs/runtime.md): keeps service.py running.
# Idempotent: a second call while it runs does nothing. The dev VM's tunnel unit calls it on connect.
#   L1SVC=SERVICE_DIR bash start.sh            start (or confirm) the loop
#   L1SVC=SERVICE_DIR bash start.sh stop       stop the loop and the service (the term ends cleanly)
# $R/service.env (optional, sourced) sets L1SVC_STATE (default state3), L1SVC_MARKETS and L1SVC_EXTRA (more
# service.py arguments), e.g. the bridge: L1SVC_STATE=state-backed L1SVC_EXTRA="--backed --bridge devnet:..."
# L1SVC_BUNDLE names one bundle for every market (a 100k-scale build takes its market at run time; then
# L1SVC_EXTRA also carries --accounts 100000); without it each market runs its own bundle-m<id>.
# The dev chain runs with the test faucet (service.py --test-faucet: the bridge's moves into a market are
# faucet deposits); L1SVC_TEST_FAUCET=0 leaves it off, as a production sink (TC_TEST_FAUCET=0) requires.
# Validator keys (docs/keys-and-identity.md): L1SVC_VALIDATOR_KEYS=1 runs the four key holders
# (validator_keys.py: keys from getrandom(), in memory only) in $R/validator-keys and passes --validator-keys; they
# outlive the service and its restarts (`stop` leaves them running). `stop-holders` stops them: their keys are gone,
# and the next start is a new identity for every validator (the service then writes the SetAttesters Solana needs).
# Without it the TEST recipe validators (--test-recipe-validators), as before. L1SVC_PRODUCTION_ROOTS=1 drops
# --test-recipe-roots: no genesis root from a recipe (accounts open on the chain; needs --no-legacy-signing in
# L1SVC_EXTRA).
# The test faucet (service.py --test-faucet: the gateway-mode bridge's moves into a market are faucet deposits) only
# with L1SVC_TEST_FAUCET=1 (dev opts in; off by default, as a production sink, TC_TEST_FAUCET=0, requires). Legacy
# signing likewise only when L1SVC_EXTRA names --legacy-signing.
# L1SVC_PROFILE=production (or production-credit) runs the named profile (profiles/NAME.env: its service flags, no faucet; with
# L1SVC_BRIDGE=devnet:CONFIG or mainnet:CONFIG (bridge/carryover/LIVE-BRIDGE.md) and optionally L1SVC_BRIDGE_SOURCES): the
# loop first runs service.py --check-profile
# with the same arguments and does not start if the profile refuses them (event profile-refused in service.log).
# The AMBA/USDC spot market (docs/markets.md, service_spot.py): an L1SVC_MARKETS entry
# SYMBOL=ID:DEVICES:CLIENT_PORT:spot runs on its own bundle, L1SVC_SPOT_BUNDLE (else bundle-m<ID>; never L1SVC_BUNDLE, the
# futures build), and L1SVC_SPOT_CENTRE (SYMBOL=USDC_PER_AMBA) is its first grid's centre (--spot-centre; a new chain only).
# Its house maker runs beside the service: start_house_maker.sh (L1SVC_SPOT_MAKER_*).
# L1SVC_RANGE_RING=R runs every term on the range ring (service.py --range-ring R, in place of --spares 512): the
# card reuses its R range slots and a term runs until an admin rollover, a restart or a failure. It needs bundles
# built with TC_CB_TERM_RANGE_RING=1 (docs/runtime.md).
# L1SVC_ROSTER=FILE: the validators on separate hosts, one a host, every market on each (docs/runtime.md,
# "Three markets on four hosts"; the roster from service/hosts.py roster or multihost.py make-roster --markets; the same
# file and its control key on every host). Run on the leaders' host: start.sh starts this host's part, where not
# running: key holder 0 (on the card the roster gives validator 0), the hub (mh-hub.pid; its holder proxy in
# $R/validator-keys-proxy is the service's --validator-keys) and this host's agent (mh-agent.pid, --workdir
# $R/mh-agent), all from the bundle's driver; then the service with --roster. Every other host's key holder and agent
# (the same names there) are started by l1-dev.sh or `hosts.py up`. Key holders are always on in this layout.
# `stop-hosts` stops this host's agent and hub (the endpoints on it, and with the hub every other host's endpoints);
# `stop-holders` this host's holders, as before. `stop-mm-bot` the operator's market maker (L1SVC_MM_BOT below),
# `stop-worm-pilot` the AMBA worms' pilot (L1SVC_WORM_PILOT below).
set -u
R=${L1SVC:-/root/l1svc}
[[ -f $R/service.env ]] && . "$R/service.env"
loop=$R/loop.pid
HOLDERS=$R/validator-keys
# `start.sh check`: the profile check only (service.py --check-profile) on the arguments a start would give, with the
# service running or not: no key holder, bot or loop started, no pid file written. Its verdict on stdout, its exit code.
CHECK_ONLY=; [[ ${1:-} == check ]] && CHECK_ONLY=1
if [[ ${1:-} == stop ]]; then
  [[ -f $loop ]] && kill "$(cat "$loop")" 2>/dev/null
  [[ -f $R/service.pid ]] && kill "$(cat "$R/service.pid")" 2>/dev/null
  exit 0
fi
if [[ ${1:-} == stop-holders ]]; then
  for i in 0 1 2 3; do [[ -f $HOLDERS/holder-$i.pid ]] && kill "$(cat "$HOLDERS/holder-$i.pid")" 2>/dev/null; done
  exit 0
fi
if [[ ${1:-} == stop-mm-bot ]]; then
  [[ -f $R/mm-bot.pid ]] && kill "$(cat "$R/mm-bot.pid")" 2>/dev/null; rm -f "$R/mm-bot.pid"
  exit 0
fi
if [[ ${1:-} == stop-worm-pilot ]]; then
  [[ -f $R/worm-pilot.pid ]] && kill -- -"$(cat "$R/worm-pilot.pid")" 2>/dev/null; rm -f "$R/worm-pilot.pid"
  exit 0
fi
if [[ ${1:-} == stop-hosts ]]; then
  for n in mh-agent mh-hub; do [[ -f $R/$n.pid ]] && kill "$(cat "$R/$n.pid")" 2>/dev/null; rm -f "$R/$n.pid"; done
  exit 0
fi
cd "$R/src/tensor/tests/testnet/cb/service"
# The profile first: it sets the key holders and production roots (profiles/production.env).
PROFILE_FLAGS=
if [[ -n ${L1SVC_PROFILE:-} ]]; then
  . "profiles/$L1SVC_PROFILE.env"
  # No L1SVC_BRIDGE: deposits closed (no bridge, no validator observes Solana); with it, the validators' bridge.
  [[ -n ${L1SVC_BRIDGE:-} ]] && PROFILE_FLAGS="$PROFILE_FLAGS --bridge $L1SVC_BRIDGE"
  [[ -n ${L1SVC_BRIDGE_SOURCES:-} ]] && PROFILE_FLAGS+=" --bridge-sources $L1SVC_BRIDGE_SOURCES"
fi
KEYS=--test-recipe-validators
MULTIHOST=
alive() { [[ -f $1 ]] && kill -0 "$(cat "$1")" 2>/dev/null; }
if [[ -n ${L1SVC_ROSTER:-} ]]; then
  # Validators on separate hosts: this host's key holder 0, the hub and this host's agent (the bundle's multihost.py,
  # the launcher's own), each left running when it runs.
  DRV=${L1SVC_BUNDLE:-$R/bundle-m1}/driver
  # Validator 0's card and host (the same in every market); the roster checked as the hub will read it.
  python3 -B "$DRV/multihost.py" check --roster "$L1SVC_ROSTER" > /dev/null || { echo "L1SVC_ROSTER: $L1SVC_ROSTER refused"; exit 1; }
  read -r CARD0 HOST0 <<< "$(python3 -I -c '
import json, sys
r = json.load(open(sys.argv[1]))
e = (next(iter(r["markets"].values())) if "markets" in r else r)["endpoints"]["0"]
print(e["card"], e["host"])' "$L1SVC_ROSTER")"
  mkdir -p -m 700 "$HOLDERS"
  if ! python3 -B ../pinned/bundle/driver/validator_keys.py public --dir "$HOLDERS" --validator 0 > /dev/null 2>&1; then
    TRAFFIC_FALCON_LIB=$R/ref/falcon-reference.so setsid nohup python3 -B ../pinned/bundle/driver/validator_keys.py serve \
      --dir "$HOLDERS" --validator 0 --card "${CARD0:-0}" \
      --cubin "${L1SVC_BUNDLE:-$R/bundle-m1}/bin/key-holder-3060.cubin" >> "$R/key-holders.log" 2>&1 < /dev/null &
    echo $! > "$HOLDERS/holder-0.pid"
  fi
  if ! alive "$R/mh-hub.pid"; then
    setsid nohup python3 -B "$DRV/multihost.py" hub --roster "$L1SVC_ROSTER" --holder-proxy "$R/validator-keys-proxy" \
      >> "$R/mh-hub.log" 2>&1 < /dev/null &
    echo $! > "$R/mh-hub.pid"
    sleep 1
  fi
  if ! alive "$R/mh-agent.pid"; then
    setsid nohup python3 -B "$DRV/multihost.py" agent --roster "$L1SVC_ROSTER" --host "$HOST0" --workdir "$R/mh-agent" \
      --holders "$HOLDERS" >> "$R/mh-agent.log" 2>&1 < /dev/null &
    echo $! > "$R/mh-agent.pid"
  fi
  KEYS="--validator-keys $R/validator-keys-proxy"
  MULTIHOST="--roster $L1SVC_ROSTER"
  # The observer on validator 0's own card (one card a host) needs TC_TERM_LIVE_CLIENT_DEVICE=0;
  # the bundle's profile.json says 1 (the observer on a card of its own), which the launcher refuses with this
  # roster (2 December: every term "exited before it was ready"). The roster decides.
  SHARED=$(python3 -I -c '
import json, sys
r = json.load(open(sys.argv[1]))
e = (next(iter(r["markets"].values())) if "markets" in r else r)["endpoints"]
print(1 if (e["4"]["host"], e["4"]["card"]) == (e["0"]["host"], e["0"]["card"]) else 0)' "$L1SVC_ROSTER")
  [[ $SHARED == 1 ]] && MULTIHOST="$MULTIHOST --set TC_TERM_LIVE_CLIENT_DEVICE=0"
elif [[ ${L1SVC_VALIDATOR_KEYS:-0} == 1 ]]; then
  KEYS="--validator-keys $HOLDERS"
  mkdir -p -m 700 "$HOLDERS"
  for i in 0 1 2 3; do
    python3 -B ../pinned/bundle/driver/validator_keys.py public --dir "$HOLDERS" --validator $i > /dev/null 2>&1 && continue
    [[ -n $CHECK_ONLY ]] && continue
    # Validator i's keys live on card i (L1SVC_HOLDER_CARDS, default 0 1 2 3), in the holder's own CUDA context.
    cards=(${L1SVC_HOLDER_CARDS:-0 1 2 3})
    TRAFFIC_FALCON_LIB=$R/ref/falcon-reference.so setsid nohup python3 -B ../pinned/bundle/driver/validator_keys.py serve \
      --dir "$HOLDERS" --validator $i --card "${cards[$i]}" \
      --cubin "${L1SVC_BUNDLE:-$R/bundle-m1}/bin/key-holder-3060.cubin" >> "$R/key-holders.log" 2>&1 < /dev/null &
    echo $! > "$HOLDERS/holder-$i.pid"
  done
fi
# L1SVC_MM_BOT=DIR (mm_bot.py keygen's folder): the operator's market maker on the unified AMBA chain (contract 21.20),
# mm_bot.py run: house_maker.py --reference chain for its slot (L1SVC_MM_BOT_ACCOUNT, default 99999) once the house is
# bound, with DIR's keys; L1SVC_MM_BOT_ARGS its settings (--levels, --size, ...). Like the key holders it outlives the
# service and its restarts (`stop` leaves it running, `stop-mm-bot` stops it): started here whenever it does not run.
if [[ -z $CHECK_ONLY && -n ${L1SVC_MM_BOT:-} ]] && ! alive "$R/mm-bot.pid"; then
  TRAFFIC_FALCON_LIB=$R/ref/falcon-reference.so setsid nohup python3 -B mm_bot.py run --dir "$L1SVC_MM_BOT" \
    --gateway "${L1SVC_MM_BOT_GATEWAY:-http://127.0.0.1:4500}" --account "${L1SVC_MM_BOT_ACCOUNT:-99999}" \
    ${L1SVC_MM_BOT_ARGS:-} >> "$R/mm-bot.log" 2>&1 < /dev/null &
  echo $! > "$R/mm-bot.pid"
  echo "mm-bot $(cat "$R/mm-bot.pid")"
fi
# L1SVC_WORM_PILOT=DIR (amba_worm_pilot.py keygen's folder: the worms' owner): the AMBA spot market's two worms once
# registered (amba_worm_pilot.py setup), the house ladder and the arb: amba_worm_pilot.py run keeps their weights fresh
# and resumes one that stops; L1SVC_WORM_PILOT_ARGS its settings. With it the house quotes through its worm, so
# L1SVC_MM_BOT is unset. Like the bot it outlives the service (`stop-worm-pilot` stops it), and it is run again 10 s
# after it exits.
if [[ -z $CHECK_ONLY && -n ${L1SVC_WORM_PILOT:-} ]] && ! alive "$R/worm-pilot.pid"; then
  TRAFFIC_FALCON_LIB=$R/ref/falcon-reference.so setsid nohup bash -c 'while :; do python3 -B amba_worm_pilot.py run \
    --owner "$0" --state "$1/worm-pilot-state.json" --gateway "$2" $3; sleep 10; done' "$L1SVC_WORM_PILOT" "$R" \
    "${L1SVC_WORM_PILOT_GATEWAY:-http://127.0.0.1:4500}" "${L1SVC_WORM_PILOT_ARGS:-}" >> "$R/worm-pilot.log" 2>&1 < /dev/null &
  echo $! > "$R/worm-pilot.pid"
  echo "worm-pilot $(cat "$R/worm-pilot.pid")"
fi
if [[ -z $CHECK_ONLY && -f $loop ]] && kill -0 "$(cat "$loop")" 2>/dev/null; then echo "running $(cat "$loop")"; exit 0; fi
FAUCET=
[[ ${L1SVC_TEST_FAUCET:-0} == 1 ]] && FAUCET=--test-faucet
# L1SVC_SOLANA_RPC: the gateway's (and, without L1SVC_BRIDGE_SOURCES, devnet's observers') Solana endpoint (mainnet
# needs L1SVC_BRIDGE_SOURCES: four providers, service.py mainnet_source_refusals), e.g.
# keyfile:PROVIDER:/path/to/key-file (the key stays in that file: never in service.env).
[[ -n ${L1SVC_SOLANA_RPC:-} ]] && PROFILE_FLAGS+=" --solana-rpc $L1SVC_SOLANA_RPC"
# L1SVC_HOUSE_WORM=ACCOUNT runs house worm #0 on chain (the production profile requires it): the funded house account,
# with L1SVC_WORM_DIR holding libworm.so (tensor/worm/worm.cu, -DWORM_LIB) and house0.model (worm.py house0).
[[ -n ${L1SVC_HOUSE_WORM:-} ]] && PROFILE_FLAGS+=" --house-worm $L1SVC_HOUSE_WORM --house-worm-chain --worm-lib ${L1SVC_WORM_DIR:?L1SVC_WORM_DIR (libworm.so, house0.model)}/libworm.so --worm-model $L1SVC_WORM_DIR/house0.model"
# L1SVC_ORACLE_SERVICE=PATH/tensor-oracle-svc runs the oracle and settlement (the production profile requires it): each
# validator's oracle service, their keys and files in L1SVC_ORACLE_DIR (default $L1SVC/oracle; markets.json, the markets'
# definitions, is made there once). docs/oracle.md.
[[ -n ${L1SVC_ORACLE_SERVICE:-} ]] && PROFILE_FLAGS+=" --oracle ${L1SVC_ORACLE_DIR:-$L1SVC/oracle} --oracle-service $L1SVC_ORACLE_SERVICE"
# L1SVC_ORACLE_FEED=SOURCE: the index reporter (index_feed.py: solana-api[=URL], file:PATH, fixed:RAMX=V,NANDX=V) feeds
# the markets' oracle real values instead of the test sequencer's fake prices (a market defined on the fake feed switches
# once); L1SVC_ORACLE_FEED_S its interval (default 60). L1SVC_ORACLE_MARK=1 (a bundle with the worm mark, op 5): the fed
# index is also the house worm's mark, each validator's oracle service putting its rows in its own ring file.
[[ -n ${L1SVC_ORACLE_FEED:-} ]] && PROFILE_FLAGS+=" --oracle-feed $L1SVC_ORACLE_FEED --oracle-feed-every ${L1SVC_ORACLE_FEED_S:-60}"
[[ ${L1SVC_ORACLE_MARK:-0} == 1 ]] && PROFILE_FLAGS+=" --oracle-mark"
# L1SVC_CREDIT_SVC=PATH/tensor-credit-svc runs the staked-AMBA credit pool (the production-credit profile requires it;
# docs/markets.md): the pool log and each validator's credit service in L1SVC_CREDIT_DIR (default
# $R/credit). Needs L1SVC_HOUSE_WORM (the credit owner) and L1SVC_ORACLE_SERVICE (the markets' expiries).
[[ -n ${L1SVC_CREDIT_SVC:-} ]] && PROFILE_FLAGS+=" --credit ${L1SVC_CREDIT_DIR:-$R/credit} --credit-svc $L1SVC_CREDIT_SVC"
# With the credit pool (docs/bridge.md):
# L1SVC_CREDIT_STAKES=SNAPSHOT the carryover's staked entries in a new pool log's genesis (default this checkout's
# $R/src/bridge/carryover/snapshot-2026-12-03.json when that file is there: else set it, or the profile check refuses), L1SVC_CREDIT_FEED=RPC the Meteora AMBA price read
# from Solana mainnet (default the public endpoint; "none": no feed, so no capacity), L1SVC_CREDIT_FEED_S (60-300,
# default 120), L1SVC_CREDIT_CLAIMS=PROGRAM the carryover program whose claims are read (default 6EkSbgEH...; "none").
if [[ -n ${L1SVC_CREDIT_SVC:-} ]]; then
  CREDIT_STAKES=${L1SVC_CREDIT_STAKES:-$R/src/bridge/carryover/snapshot-2026-12-03.json}
  [[ $CREDIT_STAKES != none && -f $CREDIT_STAKES ]] && PROFILE_FLAGS+=" --credit-stakes $CREDIT_STAKES"
  CREDIT_FEED=${L1SVC_CREDIT_FEED:-https://api.mainnet-beta.solana.com}
  [[ $CREDIT_FEED != none ]] && PROFILE_FLAGS+=" --credit-price-feed $CREDIT_FEED --credit-feed-s ${L1SVC_CREDIT_FEED_S:-120}"
  CREDIT_CLAIMS=${L1SVC_CREDIT_CLAIMS:-6EkSbgEH4S2iRsQsrUSeZ2gcc4TDtGy9KqJkaniJE3K5}
  [[ $CREDIT_CLAIMS != none ]] && PROFILE_FLAGS+=" --credit-claims $CREDIT_CLAIMS"
fi
[[ ${L1SVC_PRODUCTION_ROOTS:-0} == 1 ]] || KEYS="$KEYS --test-recipe-roots"
# L1SVC_SHARED_CARD_HOST=1 shares one CUDA context per local card. With six markets on 4080 SUPERs,
# the estimated stack/context saving is about 10-13 GB per card, with fewer processes and CUDA
# driver workers. Key holders remain separate. The default (0) gives every endpoint its own process.
[[ ${L1SVC_SHARED_CARD_HOST:-0} == 1 ]] && PROFILE_FLAGS+=" --shared-card-host"
# L1SVC_UNIFIED_WORM_OPEN=market;units[;params]: the engine's worm on the unified chain's spot section (--unified-worm;
# docs/worm.md 6.8): L1SVC_UNIFIED_BUNDLE is then the profile's -unified-house-worm build, the
# bank opened with these words at its first worm-on term (TC_TERM_UNIFIED_WORM_VM_OPEN; only the unified chain takes it)
# and carried after.
[[ -n ${L1SVC_UNIFIED_WORM_OPEN:-} ]] && PROFILE_FLAGS+=" --unified-worm --set TC_TERM_UNIFIED_WORM_VM_OPEN=$L1SVC_UNIFIED_WORM_OPEN"
# L1SVC_CAPPED_RANGES enables capped orders on each futures market. At listing its tail pool defaults
# to the house/credit owner, sigma to Solana's 40% annualized vol scaled to market ticks and time
# to expiry, and spread to 25 bps on gross tail premium. Overrides apply to fresh listings.
[[ ${L1SVC_CAPPED_RANGES:-0} == 1 ]] && PROFILE_FLAGS+=" --ranges"
[[ -n ${L1SVC_RANGE_POOL:-} ]] && PROFILE_FLAGS+=" --range-pool $L1SVC_RANGE_POOL"
[[ -n ${L1SVC_RANGE_SIGMA:-} ]] && PROFILE_FLAGS+=" --range-sigma $L1SVC_RANGE_SIGMA"
[[ -n ${L1SVC_RANGE_SPREAD_BPS:-} ]] && PROFILE_FLAGS+=" --range-spread-bps $L1SVC_RANGE_SPREAD_BPS"
RANGES="--spares 512"
[[ -n ${L1SVC_RANGE_RING:-} && ${L1SVC_RANGE_RING} != 0 ]] && RANGES="--range-ring $L1SVC_RANGE_RING"
[[ -n ${L1SVC_SPOT_CENTRE:-} ]] && PROFILE_FLAGS+=" --spot-centre $L1SVC_SPOT_CENTRE"
# A weekly market (SYMBOL=ID:DEVICES:CLIENT_PORT:weekly) runs L1SVC_WEEKLY_BUNDLE (else L1SVC_BUNDLE); beside non-relisting
# futures, its transfer-format terms run its own re-listing transfer build, L1SVC_WEEKLY_TRANSFER_BUNDLE
# (--weekly-transfer-bundle), while the futures keep --transfer-bundle.
[[ -n ${L1SVC_WEEKLY_TRANSFER_BUNDLE:-} ]] && PROFILE_FLAGS+=" --weekly-transfer-bundle $L1SVC_WEEKLY_TRANSFER_BUNDLE"
BODY='
  [[ -n ${CHECK_ONLY:-} ]] || echo $$ > "$0/loop.pid"
  trap "exit 0" TERM
  # One pipeline a market (bundles from build-markets.sh), each with its leader on its own card.
  # MARKETS (from L1SVC_MARKETS, default all three) picks the pipelines this box runs.
  args=()
  for m in ${MARKETS:-RAMX NANDX BATX}; do
    case $m in
      RAMX) args+=(--market "RAMX=1:${BUNDLE:-$0/bundle-m1}:0,1,2,3:9311") ;;
      NANDX) args+=(--market "NANDX=2:${BUNDLE:-$0/bundle-m2}:1,2,3,0:9312") ;;
      BATX) args+=(--market "BATX=3:${BUNDLE:-$0/bundle-m3}:2,3,0,1:9313") ;;
      # Any other market as SYMBOL=ID:DEVICES:CLIENT_PORT, e.g. the 2027-Q1 contract RAMX-27Q1=3:0,1,2,3:9314
      # (docs/markets.md); its bundle is L1SVC_BUNDLE, else bundle-m<ID>.
      # A spot market (SYMBOL=ID:DEVICES:CLIENT_PORT:spot): its own bundle, SPOT_BUNDLE (L1SVC_SPOT_BUNDLE).
      *=*:*:*:weekly) id=${m#*=}; id=${id%%:*}; args+=(--market "${m%%=*}=$id:${WEEKLY_BUNDLE:-${BUNDLE:-$0/bundle-m$id}}:${m#*=$id:}") ;;
      *=*:*:*:spot) id=${m#*=}; id=${id%%:*}; args+=(--market "${m%%=*}=$id:${SPOT_BUNDLE:-$0/bundle-m$id}:${m#*=$id:}") ;;
      # A unified chain (SYMBOL=ID:DEVICES:CLIENT_PORT:unified, service_unified.py): its own bundle, UNIFIED_BUNDLE
      # (L1SVC_UNIFIED_BUNDLE, else bundle-u<ID>); never the futures or the spot build.
      *=*:*:*:unified) id=${m#*=}; id=${id%%:*}; args+=(--market "${m%%=*}=$id:${UNIFIED_BUNDLE:-$0/bundle-u$id}:${m#*=$id:}") ;;
      *=*:*:*) id=${m#*=}; id=${id%%:*}; args+=(--market "${m%%=*}=$id:${BUNDLE:-$0/bundle-m$id}:${m#*=$id:}") ;;
    esac
  done
  # exec: run & leaves service.pid the service itself (start.sh stop kills it); the check runs in a subshell.
  run() { TRAFFIC_FALCON_LIB=$0/ref/falcon-reference.so exec python3 -B service.py --state-dir "$0/$STATE" \
            --http 127.0.0.1:4500 "${args[@]}" $RANGES $EXTRA "$@"; }
  if [[ -n ${CHECK_ONLY:-} ]]; then (run --check-profile); exit $?; fi
  if [[ -n $CHECK ]] && ! (run $CHECK) >> "$0/service.log" 2>&1; then
    echo "{\"event\": \"profile-refused\", \"at\": \"$(date -u +%FT%TZ)\"}" >> "$0/service.log"
    rm -f "$0/loop.pid"
    exit 1
  fi
  while true; do
    run >> "$0/service.log" 2>&1 &
    echo $! > "$0/service.pid"
    wait $!
    echo "{\"event\": \"service-exited\", \"code\": $?, \"at\": \"$(date -u +%FT%TZ)\"}" >> "$0/service.log"
    sleep 5
  done'
if [[ -n $CHECK_ONLY ]]; then
  UNIFIED_BUNDLE=${L1SVC_UNIFIED_BUNDLE:-} WEEKLY_BUNDLE=${L1SVC_WEEKLY_BUNDLE:-} SPOT_BUNDLE=${L1SVC_SPOT_BUNDLE:-} BUNDLE=${L1SVC_BUNDLE:-} MARKETS=${L1SVC_MARKETS:-} STATE=${L1SVC_STATE:-state3} RANGES=$RANGES \
    EXTRA="$KEYS $MULTIHOST $FAUCET $PROFILE_FLAGS ${L1SVC_EXTRA:-}" CHECK=${L1SVC_PROFILE:+--check-profile} CHECK_ONLY=1 bash -c "$BODY" "$R"
  exit $?
fi
UNIFIED_BUNDLE=${L1SVC_UNIFIED_BUNDLE:-} WEEKLY_BUNDLE=${L1SVC_WEEKLY_BUNDLE:-} SPOT_BUNDLE=${L1SVC_SPOT_BUNDLE:-} BUNDLE=${L1SVC_BUNDLE:-} MARKETS=${L1SVC_MARKETS:-} STATE=${L1SVC_STATE:-state3} RANGES=$RANGES \
  EXTRA="$KEYS $MULTIHOST $FAUCET $PROFILE_FLAGS ${L1SVC_EXTRA:-}" CHECK=${L1SVC_PROFILE:+--check-profile} nohup bash -c "$BODY" "$R" > /dev/null 2>&1 < /dev/null &
sleep 1
echo "started $(cat "$loop")"
