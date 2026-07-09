#!/usr/bin/env bash
set -euo pipefail

VAULT="${1:-.}"
PROVIDER="${2:-deepseek}"
PORT="${3:-7860}"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "Starting LIF-Memory web tuner"
echo "Project: $PROJECT_ROOT"
echo "Vault:   $VAULT"
echo "URL:     http://127.0.0.1:$PORT"

python3 lif_web_tuner.py --vault "$VAULT" --llm-provider "$PROVIDER" --port "$PORT"
