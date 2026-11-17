#!/usr/bin/env bash
set -euo pipefail

# Uso: API_URL="http://127.0.0.1:8000" bash projeto/examples/train_models.sh
# O dataset e os YAMLs precisam estar disponíveis também no servidor da API.
EXAMPLES_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname -- "$EXAMPLES_DIR")"
API_URL="${API_URL:-http://127.0.0.1:8000}"
API_URL="${API_URL%/}"
DATASET="${DATASET:-creditcard.csv}"
TRAINING_CONFIG_DIR="${TRAINING_CONFIG_DIR:-${PROJECT_DIR}/configs}"
TRAINING_RESULTS_DIR="${TRAINING_RESULTS_DIR:-${PROJECT_DIR}/reports/training_requests}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "${PROJECT_DIR}/.venv/bin/python" ]]; then
    PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

mkdir -p -- "$TRAINING_RESULTS_DIR"
RUN_DIR="$(mktemp -d "${TRAINING_RESULTS_DIR}/run-XXXXXXXXXX")"

# Valida ambos os YAMLs antes de iniciar qualquer treino e copia seus limiares
# para o JSON: a API usa threshold da requisição, não o do YAML automaticamente.
"$PYTHON_BIN" - "$TRAINING_CONFIG_DIR" "$DATASET" "$RUN_DIR" <<'PY'
import json
import sys
from pathlib import Path

import yaml

from fraud_detection.api.schemas import ModelConfiguration, TrainRequest

config_dir, dataset, output = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
requests = []
for label in ("v1", "v2"):
    name = f"random_forest-{label}.yaml"
    config = ModelConfiguration.model_validate(yaml.safe_load((config_dir / name).read_text()))
    if config.model_type != "random_forest":
        raise ValueError(f"{name}: esperado model_type=random_forest")
    body = TrainRequest(model_type=config.model_type, configuration_artifact=name,
                        dataset=dataset, threshold=config.threshold)
    requests.append((label, config, body))
for label, config, body in requests:
    (output / f"{label}-request.json").write_text(body.model_dump_json(indent=2) + "\n")
    print(f"{label}: {config.n_estimators} árvores; seed={config.random_state}; "
          f"threshold={config.threshold}")
PY

# Treinar não requer um modelo carregado: consulte liveness, não readiness.
curl --silent --show-error --fail-with-body "$API_URL/health/live"
printf '\nRespostas desta execução: %s\n' "$RUN_DIR"

for LABEL in v1 v2; do
  RESPONSE="${RUN_DIR}/${LABEL}-response.json"
  printf '\nTreinando %s...\n' "$LABEL"
  # Sem retry automático: repetir POST pode criar outro artefato/treino.
  if curl --silent --show-error --fail-with-body \
    "$API_URL/v1/train" \
    -H "Content-Type: application/json" \
    --data-binary "@${RUN_DIR}/${LABEL}-request.json" \
    --output "$RESPONSE"; then
    "$PYTHON_BIN" - "$RESPONSE" <<'PY'
import json
import sys
from pathlib import Path

body = json.loads(Path(sys.argv[1]).read_text())
print(f"Versão: {body['model_version']}")
print(f"Artefatos no servidor: {body['artifact_directory']}")
for name in body["files"]:
    if name.endswith(".joblib"):
        print(f"Modelo: {name}")
PY
  else
    STATUS=$?
    printf 'Falha no treino %s. Resposta em %s\n' "$LABEL" "$RESPONSE" >&2
    if [[ -f "$RESPONSE" ]]; then
      cat -- "$RESPONSE" >&2
    fi
    exit "$STATUS"
  fi
done

printf '\nDois treinos concluídos. Respostas salvas em: %s\n' "$RUN_DIR"
