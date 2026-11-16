#!/usr/bin/env bash
set -euo pipefail

# Uso: API_URL="https://sua-api" bash projeto/examples/predict.sh [payload.json]
# Sem API_URL, usa a API local. O payload é relativo à pasta deste script.
API_URL="${API_URL:-http://127.0.0.1:8000}"
API_URL="${API_URL%/}"
EXAMPLES_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PAYLOAD="${EXAMPLES_DIR}/${1:-payload.json}"

if [[ ! -f "$PAYLOAD" ]]; then
  printf 'Payload não encontrado: %s\n' "$PAYLOAD" >&2
  exit 1
fi

curl --silent --show-error --fail-with-body "$API_URL/health/ready"
printf '\n'

# Respostas 4xx/5xx são exibidas e fazem o script terminar com erro.
curl --silent --show-error --fail-with-body \
  "$API_URL/v1/predict" \
  -H "Content-Type: application/json" \
  --data-binary "@$PAYLOAD"
printf '\n'
