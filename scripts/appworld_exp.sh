#!/usr/bin/env bash
#
# appworld_exp.sh — run AppWorld through JiuwenSwarm → router gateway, one
# group at a time. docs/zh/appworld_eval_plan.md is the design.
#
#   MODE=S  DATASET=dev LIMIT=2 bash scripts/appworld_exp.sh     # smoke: 2 dev tasks, static
#   MODE=S  DATASET=test_normal bash scripts/appworld_exp.sh     # static router, 168 tasks
#   MODE=B4 DATASET=test_normal bash scripts/appworld_exp.sh     # bandit B4 + explore
#   MODE=S  TASKS=50e1ac9_1,50e1ac9_2 bash scripts/appworld_exp.sh
#
# Each rep: fresh gateway process (the bandit store starts empty), the
# JiuwenSwarm instance restarted with its aw-* sessions and workspaces wiped,
# the AppWorld driver (examples/appworld/run_appworld.py) runs the tasks, the
# gateway's /router/stats is sampled into stats.jsonl while it runs, and the
# gateway is stopped afterwards (draining pending judge scores). Results land
# in .e2e/aw/<MODE>-<dataset>-rep<n>-<timestamp>/.
#
# Environment: MODE (required) S|B4; DATASET (dev); TASKS (overrides
# DATASET); LIMIT (all); REPS (1); OPENROUTER_API_KEY (required: backends and
# the bandit judge).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

MODE="${MODE:?set MODE=S|B4}"
DATASET="${DATASET:-dev}"
TASKS="${TASKS:-}"
LIMIT="${LIMIT:-0}"
REPS="${REPS:-1}"
STATS_EVERY="${STATS_EVERY:-120}"   # seconds between /router/stats samples

case "$MODE" in
  S) PROFILE=configs/aw_static.toml ;;
  B4) PROFILE=configs/aw_bandit_v4.toml ;;
  *) echo "MODE must be S or B4" >&2; exit 2 ;;
esac
: "${OPENROUTER_API_KEY:?OPENROUTER_API_KEY is required}"

set -a
# shellcheck source=../configs/aw.env
. configs/aw.env
set +a
export ROUTER_PROFILE="$PROFILE"

STATE="$REPO/${E2E_STATE_DIR}"
mkdir -p "$STATE/logs"
RV=.venv/bin/python
AWPY="$AW_VENV/bin/python"
JWPY="$APP_VENV/bin/python"
MCP_URL="http://127.0.0.1:${AW_MCP_PORT}/mcp"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

router_stats() { curl -sf "http://${ROUTER_HOST}:${ROUTER_PORT}/router/stats" || true; }

stop_gateway() {
  "$RV" scripts/start_router.py --stop >/dev/null 2>&1 || true
}

jw_ports_busy() {
  ss -ltn 2>/dev/null | grep -qE ":($JW_AGENT_SERVER_PORT|$JW_WEB_PORT|$JW_GATEWAY_PORT) "
}

stop_jiuwenswarm() {
  "$RV" scripts/start_jiuwenswarm.py --stop >/dev/null 2>&1 || true
  # --stop signals the launcher's process group; a detached agentserver can
  # survive it. Kill only this instance's processes (its JIUWENSWARM_HOME is
  # in their environment), never the PinchBench one sharing the venv.
  for pid in $(pgrep -f "$APP_VENV/bin/python -m jiuwenswarm" || true); do
    if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "JIUWENSWARM_HOME=$JIUWENSWARM_HOME"; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  for _ in $(seq 1 20); do jw_ports_busy || break; sleep 1; done
  if jw_ports_busy; then log "JiuwenSwarm ports still busy after stop; aborting"; exit 1; fi
  rm -rf "$JIUWENSWARM_HOME"/.jiuwenswarm/agent/sessions/aw-* \
         "$JIUWENSWARM_HOME"/.jiuwenswarm/config/runtime_state/aw-*.yaml \
         "$JW_WORKSPACE_ROOT"/* 2>/dev/null || true
}

start_jiuwenswarm() {
  # First run: initialise the home, then adapt its config.yaml before the
  # instance ever starts (start_jiuwenswarm.py skips init once .env exists).
  if [ ! -f "$JIUWENSWARM_HOME/.jiuwenswarm/config/config.yaml" ]; then
    log "initialising JiuwenSwarm home $JIUWENSWARM_HOME"
    mkdir -p "$JIUWENSWARM_HOME"
    (cd "$JIUWENSWARM_HOME" && JIUWENSWARM_HOME="$JIUWENSWARM_HOME" TMPDIR="$STATE/tmp" "$APP_VENV/bin/jiuwenswarm-init" >/dev/null)
  fi
  "$JWPY" examples/appworld/patch_jw_config.py "$JIUWENSWARM_HOME" --mcp-url "$MCP_URL" --max-iterations "$JW_MAX_ITERATIONS"
  "$RV" scripts/start_jiuwenswarm.py
}

mkdir -p "$STATE/tmp"
for rep in $(seq 1 "$REPS"); do
  TS="$(date +%Y%m%d-%H%M%S)"
  SET="${TASKS:+custom}"; SET="${SET:-$DATASET}"
  RUN_DIR="$STATE/${MODE}-${SET}-rep${rep}-${TS}"
  mkdir -p "$RUN_DIR"
  export ROUTER_DECISION_LOG="$RUN_DIR/router_decisions.jsonl"
  export ROUTER_DUMP_REQUESTS="$RUN_DIR/forwarded_requests.jsonl"
  export JW_GATEWAY_URL="ws://127.0.0.1:${JW_GATEWAY_PORT}/tui"
  export JW_RUN_NONCE="${MODE}${rep}-${TS}"
  export JW_MODE

  log "=== MODE=$MODE set=$SET rep=$rep -> $RUN_DIR"
  {
    echo "mode=$MODE rep=$rep profile=$PROFILE dataset=$DATASET tasks=${TASKS:-} limit=$LIMIT"
    echo "router_commit=$(git rev-parse HEAD) router_branch=$(git rev-parse --abbrev-ref HEAD) dirty=$(git status --porcelain | wc -l)"
    echo "appworld_root=$APPWORLD_ROOT appworld_version=$("$AWPY" -c 'import appworld; print(appworld.__version__)')"
    echo "jiuwenswarm_home=$JIUWENSWARM_HOME session_nonce=$JW_RUN_NONCE"
    echo "started=$TS"
  } > "$RUN_DIR/run_meta.txt"
  cp "$PROFILE" "$RUN_DIR/profile.toml"
  # The branch may carry uncommitted work: keep exactly what ran.
  git diff HEAD > "$RUN_DIR/working_tree.patch"
  git ls-files --others --exclude-standard -z | tar --null -T - -czf "$RUN_DIR/untracked.tgz" 2>/dev/null || true

  # 1. gateway: always a fresh process so the bandit store starts empty.
  stop_gateway
  : > "$STATE/logs/router_gateway.log" 2>/dev/null || true
  log "starting router gateway ($PROFILE)"
  "$RV" scripts/start_router.py

  # 2. Stop the previous JiuwenSwarm instance before the driver starts, so the
  #    driver's wait for the Gateway can only see the new instance.
  log "stopping JiuwenSwarm instance"
  stop_jiuwenswarm

  # 3. AppWorld driver: it serves the MCP tool JiuwenSwarm connects to, then
  #    waits for JiuwenSwarm's Gateway before running any task.
  ARGS=(--run-dir "$RUN_DIR" --dataset "$DATASET" --limit "$LIMIT"
        --gateway-url "$JW_GATEWAY_URL" --mode "$JW_MODE" --mcp-port "$AW_MCP_PORT"
        --workspace-root "$JW_WORKSPACE_ROOT" --run-label "$(basename "$RUN_DIR")")
  [ -n "$TASKS" ] && ARGS+=(--task-ids "$TASKS")
  if ss -ltn 2>/dev/null | grep -qE ":${AW_MCP_PORT} "; then log "MCP port $AW_MCP_PORT busy; aborting"; exit 1; fi
  log "starting AppWorld driver: ${ARGS[*]}"
  (cd "$APPWORLD_ROOT" && exec "$AWPY" -u "$REPO/examples/appworld/run_appworld.py" "${ARGS[@]}") > "$RUN_DIR/driver.log" 2>&1 &
  DRIVER=$!
  for _ in $(seq 1 60); do ss -ltn 2>/dev/null | grep -qE ":${AW_MCP_PORT} " && break; sleep 1; done

  # 4. JiuwenSwarm: started with fresh sessions, MCP server registered.
  log "starting JiuwenSwarm instance"
  start_jiuwenswarm

  # 5. stats sampler, then wait for the driver
  (
    while :; do
      s="$(router_stats)"
      [ -n "$s" ] && printf '{"ts":%s,"stats":%s}\n' "$(date +%s)" "$s" >> "$RUN_DIR/stats.jsonl"
      sleep "$STATS_EVERY"
    done
  ) &
  SAMPLER=$!
  set +e
  wait "$DRIVER"
  DRIVER_EXIT=$?
  set -e
  log "driver exit=$DRIVER_EXIT"

  # 6. wrap up
  kill "$SAMPLER" 2>/dev/null || true
  router_stats > "$RUN_DIR/stats_final.json" || true
  stop_gateway
  cp "$STATE/logs/router_gateway.log" "$RUN_DIR/gateway.log" 2>/dev/null || true
  cp "$STATE/logs/jiuwenswarm.log" "$RUN_DIR/jiuwenswarm.log" 2>/dev/null || true
  echo "finished=$(date +%Y%m%d-%H%M%S) driver_exit=$DRIVER_EXIT" >> "$RUN_DIR/run_meta.txt"

  if [ -f scripts/appworld_summarize.py ]; then
    "$RV" scripts/appworld_summarize.py "$RUN_DIR" > "$RUN_DIR/summary.md" 2>"$RUN_DIR/summary.err" || log "summarize failed (see summary.err)"
    log "summary: $RUN_DIR/summary.md"
  fi
  log "=== done MODE=$MODE rep=$rep"
done
