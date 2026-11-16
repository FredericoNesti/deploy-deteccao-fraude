# Exemplos de chamadas da API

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
