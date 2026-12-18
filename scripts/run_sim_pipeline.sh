#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(dirname -- "$script_dir")"
python_bin="${G1_PLAYGROUND_PYTHON:-python}"
simulator_pid=""
policy_pid=""

if ! command -v "$python_bin" >/dev/null 2>&1; then
    echo "Python executable '$python_bin' was not found; activate the project environment first" >&2
    exit 127
fi

usage() {
    cat <<'EOF'
Usage: bash scripts/run_sim_pipeline.sh [HYDRA_OVERRIDE ...]

Starts the G1 MuJoCo simulator and the locomotion policy.
Example: bash scripts/run_sim_pipeline.sh recording.enabled=true
EOF
}

stop_simulator() {
    if [[ -z "$simulator_pid" ]] || ! kill -0 "$simulator_pid" 2>/dev/null; then
        return
    fi
    kill -INT "$simulator_pid" 2>/dev/null || true
    for _ in {1..60}; do
        if ! kill -0 "$simulator_pid" 2>/dev/null; then
            wait "$simulator_pid" 2>/dev/null || true
            return
        fi
        sleep 0.05
    done
    kill -TERM "$simulator_pid" 2>/dev/null || true
    wait "$simulator_pid" 2>/dev/null || true
}

stop_policy() {
    if [[ -z "$policy_pid" ]] || ! kill -0 "$policy_pid" 2>/dev/null; then
        return
    fi
    kill -INT "$policy_pid" 2>/dev/null || true
    for _ in {1..60}; do
        if ! kill -0 "$policy_pid" 2>/dev/null; then
            wait "$policy_pid" 2>/dev/null || true
            return
        fi
        sleep 0.05
    done
    kill -TERM "$policy_pid" 2>/dev/null || true
    wait "$policy_pid" 2>/dev/null || true
}

stop_processes() {
    # Stop physics before the command publisher so the simulator watchdog does
    # not report an expected policy shutdown as a fault.
    stop_simulator
    stop_policy
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi

cd "$repo_dir"

overrides=("$@")
deployment_is_set=false
for override in "${overrides[@]}"; do
    case "$override" in
        deployment=sim) deployment_is_set=true ;;
        deployment=*)
            echo "run_sim_pipeline.sh only supports deployment=sim" >&2
            exit 2
            ;;
    esac
done

if [[ "$deployment_is_set" == false ]]; then
    overrides+=("deployment=sim")
fi

mkdir -p logs
timestamp="$(date +%Y%m%d-%H%M%S)"
simulator_log="logs/simulate-$timestamp.log"

echo "Starting MuJoCo; simulator output: $simulator_log"
(
    trap - INT TERM
    exec "$python_bin" scripts/simulate.py
) >"$simulator_log" 2>&1 &
simulator_pid=$!
trap stop_processes EXIT INT TERM

for _ in {1..300}; do
    if ! kill -0 "$simulator_pid" 2>/dev/null; then
        echo "MuJoCo exited during startup. Last log lines:" >&2
        tail -40 "$simulator_log" >&2
        exit 1
    fi
    if grep -Fxq "G1 simulator ready" "$simulator_log"; then
        break
    fi
    sleep 0.05
done

if ! grep -Fxq "G1 simulator ready" "$simulator_log"; then
    echo "Simulator startup timed out. See $simulator_log" >&2
    exit 1
fi

echo "Starting policy in this terminal"
(
    trap - INT TERM
    exec "$python_bin" scripts/pipeline.py "${overrides[@]}" </dev/tty >/dev/tty 2>&1
) &
policy_pid=$!
set +e
wait "$policy_pid"
policy_status=$?
set -e
exit "$policy_status"
