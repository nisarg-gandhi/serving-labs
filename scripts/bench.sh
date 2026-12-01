#!/usr/bin/env bash
# Benchmark named server configurations under identical load.
# Configs alternate inside every repeat so slow drift (heat, background apps)
# affects all of them equally. Each run gets a fresh server and its own CSV name.
#
# Usage:
#   scripts/bench.sh
#   CONFIGS="nobatch:BACKEND=onnx batch_t8:BACKEND=onnx,BATCHING=on,ORT_THREADS=8" \
#       USERS="32 64" OUT=results/raw/exp4 scripts/bench.sh
#
# Options (environment variables):
#   CONFIGS   space-separated "name:KEY=VAL,KEY=VAL" entries. Allowed keys:
#             BACKEND BATCHING ORT_THREADS MAX_BATCH MAX_WAIT_MS ENDPOINT MODEL_PATH RUNNER APP_DIR (load the app from another source folder) (docker = run in the serving-labs image).
#             If unset, one config per entry in BACKENDS (name = backend).
#   BACKENDS="torch onnx"  USERS="1 32"  REPEATS=3  DURATION=60s  PORT=8000
#   OUT=results/raw/bench
#   ALLOW_LOW_POWER=1  run even if the power profile is not "performance"
set -euo pipefail

BACKENDS="${BACKENDS:-torch onnx}"
USERS="${USERS:-1 32}"
REPEATS="${REPEATS:-3}"
DURATION="${DURATION:-60s}"
PORT="${PORT:-8000}"
OUT="${OUT:-results/raw/bench}"
ALLOWED_KEYS=" BACKEND BATCHING ORT_THREADS MAX_BATCH MAX_WAIT_MS ENDPOINT MODEL_PATH RUNNER APP_DIR "

if [ -z "${CONFIGS:-}" ]; then
    CONFIGS=""
    for b in $BACKENDS; do
        CONFIGS="$CONFIGS $b:BACKEND=$b"
    done
fi

# Parse and validate every config before starting anything.
declare -A CONFIG_ENV
CONFIG_NAMES=()
for entry in $CONFIGS; do
    name="${entry%%:*}"
    settings="${entry#*:}"
    if [ "$name" = "$entry" ] || [ -z "$name" ] || [ -z "$settings" ]; then
        echo "Bad config '$entry': expected name:KEY=VAL,KEY=VAL" >&2
        exit 1
    fi
    if [[ ! "$name" =~ ^[A-Za-z0-9_-]+$ ]]; then
        echo "Bad config name '$name': use letters, digits, - and _ only" >&2
        exit 1
    fi
    if [ -n "${CONFIG_ENV[$name]+x}" ]; then
        echo "Duplicate config name '$name'" >&2
        exit 1
    fi
    IFS=',' read -ra pairs <<< "$settings"
    for pair in "${pairs[@]}"; do
        key="${pair%%=*}"
        if [ "$key" = "$pair" ] || [[ "$ALLOWED_KEYS" != *" $key "* ]]; then
            echo "Bad setting '$pair' in config '$name'. Allowed keys:$ALLOWED_KEYS" >&2
            exit 1
        fi
    done
    CONFIG_ENV[$name]="${pairs[*]}"
    CONFIG_NAMES+=("$name")
done

# Use only locally cached model files: no Hugging Face network calls (and no
# rate limits) while a benchmark is running.
export HF_HUB_OFFLINE=1

profile="$(powerprofilesctl get 2>/dev/null || echo unknown)"
echo "power profile: $profile"
if [ "$profile" != "performance" ] && [ "${ALLOW_LOW_POWER:-0}" != "1" ]; then
    echo "Power profile is '$profile'. Plug in AC and run: powerprofilesctl set performance" >&2
    echo "(or set ALLOW_LOW_POWER=1 for a throwaway test run)" >&2
    exit 1
fi

ac="$(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1 || true)"
echo "AC power: ${ac:-unknown}"
if [ "$ac" = "0" ] && [ "${ALLOW_LOW_POWER:-0}" != "1" ]; then
    echo "Running on battery. Plug in AC first (or set ALLOW_LOW_POWER=1 for a throwaway test run)." >&2
    exit 1
fi

if curl -s -m 2 "localhost:$PORT/health" >/dev/null; then
    echo "Port $PORT is already in use. Stop the running server first." >&2
    exit 1
fi

mkdir -p "$OUT"
{
    echo "date: $(date -Iseconds)"
    echo "power profile: $profile"
    echo "users: $USERS  repeats: $REPEATS  duration: $DURATION"
    for name in "${CONFIG_NAMES[@]}"; do
        echo "$name: ${CONFIG_ENV[$name]}"
    done
} > "$OUT/configs.txt"

CONTAINER="serving-labs-bench"
server_pid=""
cleanup() {
    if [ -n "$server_pid" ]; then
        kill "$server_pid" 2>/dev/null || true
    fi
    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
}
trap cleanup EXIT

for rep in $(seq 1 "$REPEATS"); do
    for users in $USERS; do
        for name in "${CONFIG_NAMES[@]}"; do
            run="${name}_u${users}_r${rep}"
            echo "== $run (${CONFIG_ENV[$name]}) =="

            if [ "${ALLOW_LOW_POWER:-0}" != "1" ] && \
               [ "$(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1)" = "0" ]; then
                echo "AC power was unplugged before $run. Stopping; earlier runs are kept." >&2
                exit 1
            fi

            if [[ " ${CONFIG_ENV[$name]} " == *" RUNNER=docker "* ]]; then
                docker_env=()
                for pair in ${CONFIG_ENV[$name]}; do
                    [ "${pair%%=*}" = "RUNNER" ] || docker_env+=(-e "$pair")
                done
                docker run --rm --name "$CONTAINER" -p "$PORT:8000" "${docker_env[@]}" \
                    -v "$PWD/models:/app/models:ro" \
                    -v "$HOME/.cache/huggingface:/root/.cache/huggingface:ro" \
                    serving-labs uvicorn serving_labs.app:app \
                    --host 0.0.0.0 --port 8000 --log-level warning &
            else
                app_dir_args=()
                for pair in ${CONFIG_ENV[$name]}; do
                    if [ "${pair%%=*}" = "APP_DIR" ]; then app_dir_args=(--app-dir "${pair#*=}"); fi
                done
                # shellcheck disable=SC2086
                env ${CONFIG_ENV[$name]} .venv/bin/uvicorn serving_labs.app:app \
                    "${app_dir_args[@]}" --port "$PORT" --log-level warning &
            fi
            server_pid=$!

            waited=0
            until curl -s -m 2 "localhost:$PORT/health" >/dev/null; do
                if ! kill -0 "$server_pid" 2>/dev/null; then
                    echo "Server for config '$name' exited during startup." >&2
                    exit 1
                fi
                if [ "$waited" -ge 120 ]; then
                    echo "Server for config '$name' not healthy after 60 s." >&2
                    exit 1
                fi
                sleep 0.5
                waited=$((waited + 1))
            done

            if ! curl -sf -m 10 -X POST "localhost:$PORT/predict" \
                -H "Content-Type: application/json" -d '{"text": "smoke test"}' >/dev/null; then
                echo "Config '$name' fails on /predict. Fix it before benchmarking." >&2
                exit 1
            fi

            spawn_rate=$(( users < 8 ? users : 8 ))
            .venv/bin/locust -f loadtest/locustfile.py --host "http://localhost:$PORT" \
                --headless -u "$users" -r "$spawn_rate" -t "$DURATION" \
                --csv "$OUT/$run" --only-summary >/dev/null 2>&1

            kill "$server_pid"
            wait "$server_pid" 2>/dev/null || true
            server_pid=""
            sleep 5
        done
    done
done

.venv/bin/python scripts/summarize.py "$OUT"
