#!/usr/bin/env bash
# Manage the isolated AppWorld/JiuwenSwarm setup backed directly by EdgeTRL.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
source "${AW_EDGETRL_ENV_FILE:-$REPO/configs/aw_edgetrl.env}"
set +a
mkdir -p "$TMPDIR"
cd "$REPO/$E2E_STATE_DIR"
ACTION="${1:-status}"
if [ "$#" -gt 0 ]; then shift; fi
case "$ACTION" in
  prepare)
    "$APP_VENV/bin/python" "$REPO/scripts/prepare_appworld_edgetrl.py" "$@"
    ;;
  prepare-training)
    "$APP_VENV/bin/python" "$REPO/scripts/prepare_appworld_training.py" "$@"
    ;;
  smoke-gpu)
    "$APP_VENV/bin/python" -u "$REPO/scripts/smoke_appworld_gpu.py" "$@"
    ;;
  baseline-when-free)
    exec "$APP_VENV/bin/python" -u "$REPO/scripts/run_appworld_baseline_when_free.py" "$@"
    ;;
  evaluate-when-free)
    exec "$APP_VENV/bin/python" -u "$REPO/scripts/run_appworld_baseline_when_free.py" --mode evaluation "$@"
    ;;
  fixed-evaluation)
    exec "$APP_VENV/bin/python" -u "$REPO/scripts/run_appworld_baseline_when_free.py" --mode fixed "$@"
    ;;
  local-evaluation)
    exec "$APP_VENV/bin/python" -u "$REPO/scripts/run_appworld_baseline_when_free.py" --mode local "$@"
    ;;
  training-when-free)
    exec "$APP_VENV/bin/python" -u "$REPO/scripts/run_appworld_baseline_when_free.py" --mode reinforce_pp "$@"
    ;;
  grpo-when-free)
    exec "$APP_VENV/bin/python" -u "$REPO/scripts/run_appworld_baseline_when_free.py" --mode grpo "$@"
    ;;
  start-agent|stop-agent|status)
    ARGS=()
    [ "$ACTION" = stop-agent ] && ARGS+=(--stop)
    [ "$ACTION" = status ] && ARGS+=(--status)
    "$APP_VENV/bin/python" "$REPO/scripts/start_jiuwenswarm.py" "${ARGS[@]}"
    ;;
  start-backend|stop-backend)
    if [ "$ACTION" = start-backend ]; then BACKEND_ACTION=start; else BACKEND_ACTION=stop; fi
    bash "$EDGETRL_REPO/scripts/edgetrl_cli.sh" "$BACKEND_ACTION"
    ;;
  run)
    # Starts only the driver/MCP server; start-agent in another terminal after
    # this is listening. Services must already be configured by `prepare`.
    cd "$APPWORLD_ROOT"
    exec "$AW_VENV/bin/python" -u "$REPO/examples/appworld/run_appworld.py" \
      --gateway-url "$JW_GATEWAY_URL" --mode "$JW_MODE" \
      --mcp-port "$AW_MCP_PORT" --workspace-root "$JW_WORKSPACE_ROOT" \
      --completion-grace-s 270 "$@"
    ;;
  *)
    echo "Usage: bash scripts/appworld_edgetrl.sh {prepare|prepare-training --method METHOD|smoke-gpu [--gpu N]|baseline-when-free --run-dir DIR|evaluate-when-free --run-dir DIR --eval-checkpoint PATH --policy-label LABEL|fixed-evaluation --run-dir DIR --fixed-tier TIER|local-evaluation --run-dir DIR --local-model PATH --gpu N|training-when-free --run-dir DIR|grpo-when-free --run-dir DIR|start-agent|stop-agent|status|start-backend|stop-backend|run [driver arguments]}" >&2
    exit 2
    ;;
esac
