# JiuwenSwarm integration

The pieces that put `openjiuwen-router` between JiuwenSwarm and its model
backends. Full guide: [`docs/jiuwenswarm_e2e.md`](../../docs/jiuwenswarm_e2e.md).

| File | Role | Runs in |
|---|---|---|
| `router_gateway.py` | OpenAI-compatible HTTP host: `route()` → forward to the selected backend → `report()`; adds `X-Router-*` headers, keeps a decision log and `/router/decisions` | router venv (`.venv`) |
| `mock_backend.py` | OpenAI-compatible mock model (streaming, usage, tools ignored); replies `[mock-backend/<model>] <prompt>` | router venv |
| `app.py` | JiuwenSwarm client over the Gateway WebSocket (`/tui`); `--ping`, `--json` | JiuwenSwarm venv (`.venv-jiuwenswarm`) |
| `harmony/RouterClient.ets` | ArkTS sample calling a remote gateway (Not Verified) | HarmonyOS app |

Quick start from the repository root:

```bash
./scripts/setup.sh          # or .\scripts\setup.ps1
./scripts/run_e2e.sh        # start router + JiuwenSwarm, run tests/e2e_smoke_test.py
./scripts/stop_all.sh
```

Run the gateway by hand (router venv):

```bash
python examples/jiuwenswarm/mock_backend.py --port 8766 &
python examples/jiuwenswarm/router_gateway.py --profile configs/e2e_mock.toml --port 8765
curl -si localhost:8765/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model":"router","messages":[{"role":"user","content":"hi"}]}' | grep -i x-router
```
