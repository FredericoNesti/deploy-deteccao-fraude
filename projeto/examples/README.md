# Exemplos de chamadas da API

Para o deploy Azure, use `payload_storage.json`, que seleciona o alias `rf-v1`
sem exigir YAML de configuração na requisição. Troque `model_name` para `rf-v2`
se esse alias estiver no manifesto. O threshold de exemplo é 0.5.

```bash
API_URL="https://<fqdn-do-container-app>"
curl --fail-with-body "$API_URL/v1/models"
curl --fail-with-body "$API_URL/v1/predict" \
  -H 'Content-Type: application/json' \
  --data-binary @projeto/examples/payload_storage.json
```

[Publicação dos modelos e configuração Azure](../../docs/AZURE_DEPLOY.md).

Os seis arquivos abaixo podem ser enviados a `POST /v1/predict`. Os três válidos
usam features reais dos CSVs versionados em `tests/fixtures/`, sem enviar `Class`.
Os nomes indicam o rótulo de origem; a decisão retornada depende do modelo e do limiar.

| Payload | Resultado esperado |
| --- | --- |
| `payload.json` | 200: transação de origem legítima; usa o limiar padrão 0.9 |
| `payload_fraude.json` | 200: transação rotulada como fraude no dataset; usa o limiar padrão 0.9 |
| `payload_limiar.json` | 200: outra transação real, com `threshold: 0.5` explícito |
| `payload_sem_v1.json` | 422: falta a feature obrigatória `transaction.V1` |
| `payload_tipo_invalido.json` | 422: `transaction.Amount` é texto em vez de número |
| `payload_json_quebrado.json` | 422: JSON malformado, com vírgula sobrando antes do fechamento |

O JSON quebrado é intencional: não tente corrigi-lo ao formatar estes exemplos.
Os payloads válidos exigem uma Random Forest carregada e compatível com
`random_forest.yaml`. Readiness precisa retornar 200. Com o manifesto inicial vazio,
readiness e predições válidas retornam 503. Se você servir uma versão treinada com
outro YAML, ajuste `configuration_artifact` nos payloads para o arquivo correspondente.

Execute os comandos a partir da raiz do repositório `deploy-deteccao-fraude`.
Substitua a URL ilustrativa pelo endereço real da API:

```bash
API_URL="https://<endereco-da-sua-api>"

curl --fail-with-body "$API_URL/health/ready"

curl --fail-with-body \
  "$API_URL/v1/predict" \
  -H "Content-Type: application/json" \
  --data-binary @projeto/examples/payload.json
```

Para usar o script, escolha um dos seis nomes. Ele resolve o caminho do payload
a partir da própria pasta e também funciona quando chamado de outro diretório:

```bash
# API pública; troque o endereço ilustrativo pelo real.
API_URL="https://<endereco-da-sua-api>" bash projeto/examples/predict.sh payload.json

# API local, endereço padrão do script.
bash projeto/examples/predict.sh payload_fraude.json
bash projeto/examples/predict.sh payload_limiar.json

# Exemplos de rejeição; cada execução termina com erro HTTP 422.
bash projeto/examples/predict.sh payload_sem_v1.json
bash projeto/examples/predict.sh payload_tipo_invalido.json
bash projeto/examples/predict.sh payload_json_quebrado.json
```

O script consulta readiness antes da predição e para se o modelo estiver indisponível.
`--fail-with-body` preserva o corpo do erro e faz curl retornar código de saída 22
para respostas HTTP 4xx/5xx; nos exemplos inválidos, isso é esperado.

## Treinar com os dois YAMLs

Para treinar localmente, sem API nem script Bash, execute dentro de `projeto/`
com a `.venv` ativada, um YAML por vez:

```bash
fraude train --config configs/random_forest-v1.yaml
fraude train --config configs/random_forest-v2.yaml
```

O comando chama o método de treinamento diretamente e salva os bundles versionados
em `artifacts/training/`, com nome único contendo árvores, seed e limiar.
Os hiperparâmetros vêm do YAML. Use `--data-path` ou `--output-dir` para alterar
os caminhos locais de entrada e saída.

### Alternativa por HTTP

Com as dependências do projeto instaladas, a API iniciada e o CSV disponível no
`DATA_DIR` do servidor, execute:

```bash
# A partir da raiz do repositório; usa a API local por padrão.
bash projeto/examples/train_models.sh

# Ou informe o endereço de uma API que permita treinamento:
API_URL="https://<endereco-da-sua-api>" bash projeto/examples/train_models.sh
```

O script lê `configs/random_forest-v1.yaml` e `configs/random_forest-v2.yaml`,
valida ambos e usa o limiar de cada arquivo no JSON enviado à API. Os demais parâmetros
são lidos pela API dos YAMLs no servidor: mantenha as cópias locais e remotas iguais.
No Compose local, `configs/` já está montado no container. A API pode começar sem modelo;
o script consulta `/health/live`, sem exigir readiness.

Os treinos são sequenciais. Cada bundle recebe uma versão e um nome único de modelo,
por exemplo `random_forest-n500-seed1234-t0p5-<versao>.joblib`.
Número de árvores, seed e limiar aparecem no nome; `metadata.json` registra o nome
exato em `model_file`. Com seed nula, o nome inclui `seednull`.

Os JSONs de requisição e resposta ficam em uma pasta nova dentro de
`reports/training_requests/`, sem sobrescrever execuções anteriores. Os arquivos
joblib e os bundles completos ficam no servidor da API; o script imprime seus caminhos.
Não há download do bundle para o cliente, promoção ou upload para Azure neste script.
Em caso de erro, ele para e preserva a resposta; não repete POST automaticamente.

Opções de ambiente:

| Variável | Padrão / finalidade |
| --- | --- |
| `API_URL` | `http://127.0.0.1:8000` |
| `DATASET` | `creditcard.csv`, nome do CSV no `DATA_DIR` do servidor |
| `TRAINING_CONFIG_DIR` | Pasta `configs/` local; precisa corresponder aos YAMLs do servidor |
| `TRAINING_RESULTS_DIR` | Pasta local `reports/training_requests/` |
| `PYTHON_BIN` | Python da `.venv` do projeto, se existir; caso contrário `python3` |
