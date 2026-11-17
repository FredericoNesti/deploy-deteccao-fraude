# Detecção de fraude em cartões de crédito

Implementação orientada a objetos do notebook
[Credit Card Fraud Detection Predictive Models, de Gabriel Preda](https://www.kaggle.com/code/gpreda/credit-card-fraud-detection-predictive-models),
versão 34 consultada em 15/11/2026. Usa o dataset
[Credit Card Fraud Detection, do Machine Learning Group da ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
Inclui treinamento local, API e workflow de deploy Azure. A publicação real exige
assinatura e recursos configurados conforme o [guia Azure](../docs/AZURE_DEPLOY.md).

## Instalação

Execute a partir de `deploy-deteccao-fraude/projeto`, com Python 3.11 ou superior:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[boosting,dev]'
```

Para instalar somente Random Forest e AdaBoost, use `python -m pip install -e .`.
O extra `boosting` adiciona CatBoost, XGBoost e LightGBM; `dev` adiciona pytest e Ruff.

## Baixar os dados

```bash
fraude download
```

O comando usa o [KaggleHub oficial](https://github.com/Kaggle/kagglehub), baixa
`mlg-ulb/creditcardfraud` e coloca o CSV em **`data/raw/creditcard.csv`**.
O cache fica em `data/raw/.kagglehub/`, salvo se `KAGGLEHUB_CACHE` já estiver configurado.
Os caminhos padrão são relativos à pasta do projeto, mesmo ao executar de outro diretório.
Se o CSV já existir, ele é reutilizado. Para baixar novamente:

```bash
fraude download --force
```

Datasets públicos podem ser acessados sem autenticação. Se o Kaggle exigir login,
aceite os termos na página do dataset e configure uma credencial conforme a
[documentação de autenticação](https://github.com/Kaggle/kagglehub#authenticate):
`KAGGLE_API_TOKEN` no ambiente, `~/.kaggle/access_token` ou a chave legada
`~/.kaggle/kaggle.json`. Não coloque credenciais no código.

Toda a pasta `data/`, incluindo caches e downloads parciais, está no `.gitignore`
do repositório; somente os marcadores `.gitkeep` são versionáveis. Modelos e relatórios
gerados também são ignorados. Caso use `--data-dir` fora de `data/`, adicione esse
destino ao seu `.gitignore`.

## Analisar, treinar e prever

```bash
# Estatísticas e gráficos exportados para reports/eda/
fraude eda

# Execução padrão: Random Forest e AdaBoost
fraude train

# Todos os experimentos do notebook, incluindo LightGBM com validação cruzada
fraude train --models all

# Selecionar algoritmos individualmente
fraude train --models xgboost lightgbm

# Inferência: CSV com Time, V1...V28 e Amount; Class é opcional e ignorada
fraude predict --input data/raw/transacoes.csv
```

`fraude` também pode ser chamado como `python -m fraud_detection`.
Use `fraude train --help` para configurar estimadores, iterações, folds, threads,
seed, limiar e caminhos. A execução completa pode ser demorada, especialmente CatBoost
com profundidade 12 e LightGBM com cinco folds.

O treino gera em `artifacts/`:

- `model.joblib`: vencedor com contrato de features, ensemble de folds quando aplicável e limiar.
- `metrics.json`: configuração, versões, tamanhos/classes das partições, métricas de validação,
  métricas out-of-fold quando aplicáveis e teste final do vencedor.
- `<modelo>_feature_importance.csv`: importância das 30 features por algoritmo.

`predict` gera `reports/predictions.csv` com `fraud_probability` e `prediction`, na ordem
das linhas de entrada. Carregue arquivos joblib apenas de fontes confiáveis e use o mesmo
ambiente de dependências do treinamento para inferência.

## Treinamento offline

O treinamento por YAML roda localmente, chamando `FraudService.train()` diretamente.
Não é necessário iniciar a API ou o Docker. Com as dependências instaladas e o CSV
em `data/raw/creditcard.csv`, a execução não precisa acessar a internet.
Se ainda não preparou o ambiente e os dados, siga antes [Instalação](#instalação)
e [Baixar os dados](#baixar-os-dados); essas etapas podem exigir conexão.

Partindo da raiz do repositório `deploy-deteccao-fraude`, entre no projeto e ative
o ambiente virtual em Bash/Linux:

```bash
cd projeto
source .venv/bin/activate
```

Se você já estiver dentro de `projeto/`, execute apenas `source .venv/bin/activate`.
A ativação precisa ser repetida ao abrir outro terminal.

Edite os parâmetros nos YAMLs e treine uma versão por vez:

```bash
# Primeira configuração
fraude train --config configs/random_forest-v1.yaml

# Execute a segunda quando quiser, após concluir a primeira
fraude train --config configs/random_forest-v2.yaml
```

Cada execução usa os hiperparâmetros e o `threshold` do YAML selecionado. `random_state`
aceita inteiro ou `null`. Para informar outro CSV ou diretório de saída:

```bash
fraude train --config configs/random_forest-v1.yaml \
  --data-path data/raw/creditcard.csv \
  --output-dir artifacts/training
```

Também é possível executar sem ativar o ambiente, ainda dentro de `projeto/`:

```bash
.venv/bin/python -m fraud_detection train --config configs/random_forest-v1.yaml
```

Os bundles ficam em `artifacts/training/random_forest/<versao-unica>/`. O terminal
informa a versão, o diretório e o nome do arquivo. Cada bundle inclui:

- `<tipo>-n<arvores>-seed<seed>-t<limiar>-<versao>.joblib`: modelo treinado com nome único.
- `metadata.json`: nome do joblib em `model_file`, versão, features, limiar e checksums.
- `configuration.yaml`: configuração efetivamente utilizada.
- `metrics.json` e `random_forest_feature_importance.csv`: resultados do experimento.

Por exemplo, `random_forest-n500-seed1234-t0p5-<versao>.joblib` indica 500 árvores,
seed 1234 e limiar 0.5. Uma seed nula aparece como `seednull`. Executar novamente
gera outro bundle, preservando os anteriores. O treino offline não faz upload para
Azure nem altera o modelo servido pela API.

Para sair do ambiente virtual ao terminar:

```bash
deactivate
```

## Organização

```text
projeto/
├── pyproject.toml
├── src/fraud_detection/
│   ├── config.py       # TrainingConfig e contrato de features
│   ├── data.py         # KaggleDownloader, CreditCardDataset e DataSplit
│   ├── eda.py          # ExploratoryAnalysis
│   ├── models.py       # ModelFactory, ModelTrainer e FraudModel
│   ├── evaluation.py   # FraudEvaluator
│   ├── pipeline.py     # FraudTrainingPipeline e FraudPredictor
│   └── cli.py          # Comandos download, eda, train e predict
├── tests/
├── data/raw/           # CSV e cache ignorados pelo Git
├── artifacts/          # Modelos e métricas ignorados pelo Git
└── reports/            # EDA e predições ignoradas pelo Git
```

## Correspondência com o notebook

| Etapa original | Implementação |
| --- | --- |
| Carregamento e inspeção | `CreditCardDataset`: valida 30 features numéricas, valores finitos e Class binária |
| Distribuições, correlações, Amount/Time/Hour | `ExploratoryAnalysis`: CSVs e PNGs, sem dependência de Jupyter |
| Random Forest / AdaBoost | `ModelFactory`: 100 estimadores, seed 2018, learning rate 0.8 no AdaBoost |
| CatBoost | 500 iterações, profundidade 12, learning rate 0.02 |
| XGBoost | Até 1.000 iterações, profundidade 2, learning rate 0.039 e early stopping |
| LightGBM | Até 1.000 iterações, 7 folhas, profundidade 4, peso positivo 150 |
| LightGBM com KFold | `ModelTrainer`: cinco folds estratificados, até 2.000 iterações por fold, probabilidades/importâncias médias |
| Avaliação e importância das variáveis | `FraudEvaluator` e artefatos exportados pelo pipeline |

Adaptações deliberadas:

- As divisões usam estratificação, preservando as proporções do notebook: 64% treino,
  16% validação e 20% teste. CV usa somente os 64% de treino; os modelos dos folds
  são comparados na validação externa. O teste não participa do early stopping nem da seleção.
- ROC-AUC usa probabilidades em todos os modelos. O notebook usava classes previstas
  para alguns algoritmos, tornando a comparação inconsistente.
- A seleção usa **Average Precision (AP)** na validação por causa do desbalanceamento.
  AP resume a curva precisão-recall; não é a integral trapezoidal dessa curva.
  Também são salvos precision, recall, F1 e matriz de confusão (linhas: real; colunas:
  previsto; ordem: 0, 1). O limiar padrão é 0.5 e precisa ser avaliado para o futuro uso operacional.
- O modelo vencedor permanece ajustado no treino (ou nos folds), preservando a avaliação
  registrada. Não há reajuste automático com teste ou validação.
- AdaBoost usa o SAMME atual porque SAMME.R foi removido do scikit-learn.
  LightGBM usa callbacks atuais; a importância no CV vem dos modelos de cada fold,
  corrigindo a referência ao `clf` externo presente no notebook.
- Gráficos interativos e KDEs viraram figuras estáticas e histogramas normalizados.
  Regressões Amount/V20,V7,V2,V5 e estatísticas horárias foram mantidas. `Hour` continua
  exclusiva da EDA. Não se aplica normalização ou reamostragem adicional aos modelos de árvores.

Essas mudanças e as versões das bibliotecas impedem prometer números idênticos aos do notebook.
A divisão aleatória segue o experimento original; uma avaliação temporal e um limiar definido
por custo de fraude devem ser considerados antes do deploy.

## Verificação

```bash
python -m pytest -q
ruff check src tests
```

Os testes combinam dados sintéticos e amostras reais versionadas e simulam a rede
para validar download, contrato dos dados,
ausência de sobreposição entre partições, métricas probabilísticas, treinamento, exportação,
inferência e EDA. Testes dos modelos opcionais são pulados quando o extra `boosting` não está instalado.

## API FastAPI e Docker

A API adiciona treino explícito, inferência e avaliação de um modelo já treinado. Não treina
ao iniciar e não promove automaticamente um modelo recém-treinado. Esta entrega contém
a API, imagem Docker, Compose e CI/CD Azure. O workflow na `main` publica imagem e
release dos modelos e implanta no Container Apps, após a configuração inicial descrita
no [guia Azure](../docs/AZURE_DEPLOY.md). Não há uma URL pública criada nesta sessão.

Execute na pasta `projeto/`:

```bash
# O download dos dados é explícito e feito antes do treino.
source .venv/bin/activate
python -m pip install -e '.[boosting,dev]'
fraude download

# Linux: ajuste UID/GID em .env se não forem 1000.
cp .env.example .env
docker compose up --build -d
```

O Compose monta `data/raw/` somente para leitura, `configs/` somente para leitura e
`artifacts/` para leitura de modelos e escrita dos resultados de treino. Dados, modelos,
caches e relatórios são ignorados pelo Git e pelo build Docker. `.env` também é ignorado;
`.env.example` é versionável. O container executa sem root, com um worker.

Acesse Swagger em **http://localhost:8000/docs**, ReDoc em `/redoc` e o contrato gerado
em `/openapi.json`. Para executar sem Docker:

```bash
uvicorn fraud_detection.api.app:app --host 127.0.0.1 --port 8000
```

### Parâmetros e configurações

As três chamadas principais recebem JSON com:

| Parâmetro | Regra |
| --- | --- |
| `model_name` | Predição/avaliação: alias aprovado no manifesto, por exemplo `rf-v1` ou `rf-v2`; permite selecionar duas versões do mesmo algoritmo |
| `model_type` | Obrigatório no treino e no modo legado sem `model_name`: `random_forest`, `adaboost`, `catboost`, `xgboost`, `lightgbm` ou `lightgbm_cv` |
| `configuration_artifact` | Obrigatório no treino e no modo legado sem `model_name`: YAML dentro de `CONFIG_DIR`; pode ser omitido ao selecionar um alias |
| `threshold` | Opcional: número finito estritamente entre 0 e 1; **padrão 0.9** |
| `dataset` | Treino: CSV rotulado em `DATA_DIR`, padrão `creditcard.csv`. Teste: CSV rotulado obrigatório |
| `transaction` | Apenas inferência: objeto com exatamente `Time`, `V1` até `V28` e `Amount` |

Os nomes dos arquivos não aceitam subdiretórios ou travessia com `../`. Os caminhos
do modelo de inferência não são recebidos do cliente: são definidos no manifesto do Docker.
Os arquivos de configuração são artefatos declarativos montados pelo operador, não uploads.
O tipo informado deve coincidir com `model_type` no YAML.
Com `model_name`, o servidor usa o bundle aprovado para esse alias. O cliente não
informa URL Blob nem caminho livre de joblib. Se informar também tipo/configuração,
eles devem ser compatíveis com o modelo selecionado.

Há um YAML inicial para cada algoritmo em `configs/`. Campos aceitos: `model_type`,
`random_state`, `test_size`, `valid_size`, `n_estimators`, `max_rounds`, `early_stopping`,
`folds`, `n_jobs` e `threshold`. Os hiperparâmetros específicos restantes preservam os
valores do notebook em `ModelFactory`. Campos desconhecidos são rejeitados.
`configuration.yaml` salvo no bundle contém todos os valores resolvidos do treino.

`random_state` aceita um inteiro ou `null` no YAML. O padrão, quando o campo é
omitido, continua sendo `2018`. Exemplo para treinar sem uma seed fixa:

```yaml
model_type: random_forest
random_state: null
n_estimators: 100
```

Com `null`, a divisão dos dados e o treinamento deixam de ter reprodutibilidade
garantida entre execuções. Para comparar versões nas mesmas partições, mantenha
uma seed inteira igual nos dois arquivos. A reconstrução das partições a partir
da seed, usada no estudo retrospectivo de limiares, não é possível com `null`;
nesse caso, é necessário preservar os índices das partições do treino original.

**Limiar por chamada:** a probabilidade continua a mesma e a decisão é
`fraud_probability >= threshold`. No treino, o valor da requisição é salvo no modelo,
nos metadados e nas métricas. Na inferência e no teste, vale somente para aquela chamada;
não altera o modelo em memória ou em disco. Se omitido, vale 0.9 inclusive quando o
artefato foi treinado com outro limiar. A API prevalece sobre `threshold` no YAML.
O fingerprint de configuração ignora apenas o limiar; as demais opções devem coincidir
com o artefato carregado. Assim é possível variar a política de decisão sem retreinar.

O padrão 0.9 atende ao valor solicitado e exige um score alto para sinalizar fraude.
Ele não representa um ótimo validado: pode reduzir recall; compare precision, recall e
custos de falsos positivos/negativos antes do deploy. Os scores dos modelos não são
necessariamente probabilidades calibradas. O comando CLI anterior `fraude train` mantém
seu próprio padrão 0.5; o padrão **da API** é 0.9.

### Treino: `POST /v1/train`

```bash
curl --fail-with-body -X POST http://localhost:8000/v1/train \
  -H 'Content-Type: application/json' \
  -d '{"model_type":"random_forest","configuration_artifact":"random_forest.yaml","dataset":"creditcard.csv","threshold":0.9}'
```

Retorna **201** após terminar o treinamento síncrono. A resposta inclui `model_type`,
`model_version`, `artifact_directory`, `files` e `test_metrics`. Exemplo do formato de
diretório retornado: `/outputs/training/random_forest/<versao>`. No host, ele corresponde a
`artifacts/training/random_forest/<versao>/` e contém:

- `<tipo>-n<arvores>-seed<seed>-t<limiar>-<versao>.joblib`: modelo, features e limiar.
  Exemplo: `random_forest-n500-seed1234-t0p5-20261116T120000Z-a1b2c3d4e5f6.joblib`.
  `t0p5` significa limiar 0.5; seed nula aparece como `seednull`.
- `metadata.json`: formato do bundle, versão única, instante UTC, tipo, features, limiar,
  métricas do teste reservado, versões das bibliotecas, nome do arquivo em `model_file`
  e SHA-256 do modelo/configuração.
- `configuration.yaml`: configuração resolvida e limiar usado no treino.
- `metrics.json` e `<tipo>_feature_importance.csv`: resultados completos do experimento.

Cada treino recebe uma versão independente, com timestamp UTC e identificador aleatório;
nunca sobrescreve o modelo servido. O bundle é publicado por renomeação da pasta somente
quando estiver completo. Falhas removem arquivos temporários. O serviço permite um treino
por processo; uma segunda solicitação simultânea recebe **409**. Não há fila persistente.
O treino usa as divisões estratificadas já documentadas, sem usar o teste para ajuste.

### Configurar e treinar duas versões de Random Forest

Os arquivos [`configs/random_forest-v1.yaml`](configs/random_forest-v1.yaml) e
[`configs/random_forest-v2.yaml`](configs/random_forest-v2.yaml) são configurações
editáveis. O comando `train --config` usa os valores atuais de cada arquivo, incluindo o limiar.
Para comparar nas mesmas partições, mantenha a mesma seed inteira e as mesmas frações
nos dois YAMLs. Use o mesmo CSV, sem alterações entre as execuções.
Mais árvores não garantem desempenho melhor.

Com a `.venv` ativada e o dataset disponível, execute dentro de `projeto/`, um YAML por vez:

```bash
fraude train --config configs/random_forest-v1.yaml

fraude train --config configs/random_forest-v2.yaml
```

O comando chama `FraudService.train()` diretamente, sem HTTP, servidor ou manifesto carregado.
Com `--config`, os hiperparâmetros vêm do YAML; `--data-path` e `--output-dir` permitem
escolher o CSV e a pasta dos bundles. O padrão é `data/raw/creditcard.csv` e
`artifacts/training/`. Cada execução imprime versão, diretório e nome do joblib.
Os nomes v1/v2
identificam os experimentos; a versão efetiva do bundle é o identificador único gerado
pelo método de treino. Cada diretório contém o modelo, metadados, configuração resolvida, métricas
e importância das features. Treinar a v2 não sobrescreve a v1 nem promove o artefato.

O treino local preserva `random_state: null`, quando configurado, e o threshold do YAML.
Não executa upload para Azure nem promove modelos.

Reavalie os limiares de cada novo artefato na validação;
o valor 0.82 do estudo do modelo anterior não se aplica automaticamente ao retreino.
Não use o teste reservado para escolher os parâmetros ou o limiar.

Para publicar os bundles no Blob Storage, instale `.[azure]`, autentique com Azure CLI
e execute `fraude models upload --bundle <pasta-do-bundle> --name rf-v1`; repita com
`rf-v2`. Informe `MODEL_STORAGE_ACCOUNT_URL` e `MODEL_STORAGE_CONTAINER` no ambiente.
O comando envia os arquivos e atualiza `configs/cloud-serving.yaml` com referências
e hashes. Somente esse manifesto e o código vão para o GitHub.
O pipeline publica um snapshot por commit antes do deploy; a API pode carregar e
servir simultaneamente todos os aliases aprovados. Veja [o guia completo](../docs/AZURE_DEPLOY.md).
Não adicione campos de Storage aos YAMLs de treino: eles têm contrato próprio.

### Referenciar o artefato no Docker

Depois de treinar, copie a versão retornada para `configs/serving.yaml`:

```yaml
models:
  random_forest: /models/training/random_forest/<versao>
  # xgboost: /models/training/xgboost/<outra-versao>
```

`/models` é a montagem somente de leitura de `artifacts/`. O YAML inicial tem `models: {}`:
a API fica disponível para treino, mas readiness responde 503 até haver modelos carregados.
Para carregar o bundle explicitamente após alterar o manifesto:

```bash
docker compose restart api
```

Esse reinício local exemplifica a seleção do artefato; a estratégia de promoção/deploy fica
para depois. O arquivo de configuração passado nas chamadas deve conter os mesmos parâmetros
do treino, exceto `threshold`. Para preservar versões diferentes, use YAMLs com nomes distintos,
por exemplo `random_forest-v2.yaml`.

Os modelos são carregados uma vez na inicialização. O serviço confere checksum, tipo, lista
de features e consistência dos metadados antes de servir. Artefato ausente ou corrompido
mantém liveness, mas impede readiness. Use apenas bundles confiáveis: SHA-256 detecta
alteração acidental, não substitui assinatura e não torna joblib seguro para conteúdo não confiável.
O nome do arquivo é lido de `metadata.json`, campo `model_file`. Bundles antigos sem
esse campo continuam compatíveis, usando `model.joblib`. Os nomes únicos se aplicam
aos bundles produzidos por `/v1/train` e `fraude train --config`; sem `--config`,
o comando CLI `fraude train` mantém seu formato anterior.
Os bundles da API incluem metadados; um `model.joblib` isolado do CLI não basta para serving.

### Inferência: `POST /v1/predict`

Há [seis payloads e um script Bash em `examples/`](examples/README.md): três
requisições válidas e três exemplos inválidos, com JSON quebrado, tipo incorreto
ou feature ausente. A partir da raiz do repositório, use:

```bash
API_URL="https://<endereco-da-sua-api>"

curl --fail-with-body "$API_URL/health/ready"

curl --fail-with-body \
  "$API_URL/v1/predict" \
  -H "Content-Type: application/json" \
  --data-binary @projeto/examples/payload.json
```

Exemplo estrutural com 30 features (valores ilustrativos, não uma transação real):

```bash
curl --fail-with-body -X POST http://localhost:8000/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "model_type":"random_forest",
    "configuration_artifact":"random_forest.yaml",
    "threshold":0.9,
    "transaction":{
      "Time":0,"V1":0,"V2":0,"V3":0,"V4":0,"V5":0,"V6":0,"V7":0,
      "V8":0,"V9":0,"V10":0,"V11":0,"V12":0,"V13":0,"V14":0,
      "V15":0,"V16":0,"V17":0,"V18":0,"V19":0,"V20":0,"V21":0,
      "V22":0,"V23":0,"V24":0,"V25":0,"V26":0,"V27":0,"V28":0,"Amount":10
    }
  }'
```

Retorna **200**, com este formato (score/versão abaixo são apenas ilustrativos):

```json
{
  "model_type": "random_forest",
  "model_version": "20261115T150000Z-0123456789ab",
  "fraud_probability": 0.12,
  "prediction": 0,
  "decision": "not_fraud",
  "threshold": 0.9
}
```

Features devem ser números finitos; strings numéricas, booleanos, features ausentes ou
extras, `NaN` e infinitos são rejeitados. `Time` e `Amount` devem ser não negativos.
Os nomes têm a mesma capitalização do dataset. A ordem recebida é normalizada pelo
contrato salvo do modelo. Esta API recebe uma transação por chamada; o CLI mantém inferência em lote.

### Teste do modelo: `POST /v1/test`

```bash
curl --fail-with-body -X POST http://localhost:8000/v1/test \
  -H 'Content-Type: application/json' \
  -d '{"model_type":"random_forest","configuration_artifact":"random_forest.yaml","dataset":"test.csv","threshold":0.9}'
```

Coloque `test.csv` em `data/raw/`, contendo as 30 features e `Class` com ambas as classes.
Use um conjunto independente, não usado no treino nem na escolha de parâmetros. O endpoint
avalia **todas as linhas fornecidas**, sem retreinar, sem dividir os dados e sem alterar o modelo.
Ele não verifica a independência estatística do CSV. Retorna **200** com tipo, versão,
número de linhas e `metrics`: ROC-AUC, Average Precision, precision, recall, F1, limiar
efetivo e matriz de confusão na ordem `[0, 1]`. As duas primeiras métricas não dependem do limiar.

### Healthcheck e metadados

| Endpoint | Resposta |
| --- | --- |
| `GET /health` | Alias de liveness; 200 com `status: alive` |
| `GET /health/live` | 200 enquanto a API responde, independentemente do modelo |
| `GET /health/ready` | 200 com `status: ready` se todos os modelos do manifesto estiverem carregados; caso contrário 503 com `status: not_ready` |
| `GET /v1/models` | Lista dos modelos carregados, com aliases e metadados |
| `GET /v1/models/{model_type}` | Metadados por tipo legado ou alias (`rf-v1`); 404 para alias desconhecido e 503 se indisponível |

Readiness inclui `loaded_models`, com os tipos carregados. O `HEALTHCHECK` do Docker e do
Compose consulta liveness a cada 30 segundos, com timeout de 5 segundos, carência inicial
de 20 segundos e três tentativas. Isso permite que o container sem modelo continue utilizável
para treino; um futuro balanceador deve usar **readiness** para tráfego de inferência.

```bash
curl http://localhost:8000/health
curl --fail-with-body http://localhost:8000/health/ready
curl --fail-with-body http://localhost:8000/v1/models/random_forest
docker compose ps
```

### Erros e variáveis de ambiente

Erros de negócio, validação e HTTP usam o mesmo envelope:

```json
{"error":{"code":"model_unavailable","message":"O modelo solicitado não está carregado."}}
```

| Status | Situação |
| --- | --- |
| 403 | Treino ou avaliação HTTP desabilitados no ambiente público |
| 404 | Arquivo/configuração/dataset inexistente ou rota desconhecida |
| 409 | Tipo incompatível, configuração diferente da do artefato ou treino ocupado |
| 422 | JSON/feature/limiar/configuração/dataset inválido |
| 503 | Modelo solicitado indisponível |
| 500 | Falha interna, com detalhes apenas no log do servidor |

A resposta 503 de **readiness** usa o contrato de health, não o envelope de erro.

| Variável | Docker / finalidade |
| --- | --- |
| `API_PORT` | Porta publicada no host, padrão 8000 (Compose) |
| `IMAGE_TAG` | Tag da imagem, padrão `local`; futuramente use o hash do commit |
| `LOCAL_UID`, `LOCAL_GID` | UID/GID do usuário no Compose para escrever em `artifacts/` |
| `CONFIG_DIR` | `/app/configs`: YAMLs de configuração |
| `DATA_DIR` | `/data`: datasets para treino e teste |
| `TRAINING_OUTPUT_DIR` | `/outputs/training`: bundles gerados |
| `MODEL_MANIFEST` | `/app/configs/serving.yaml`: mapa de tipos para diretórios de bundles |
| `MODEL_STORAGE_ACCOUNT_URL`, `MODEL_STORAGE_CONTAINER` | Conta HTTPS e container Blob privado |
| `MODEL_MANIFEST_BLOB`, `MODEL_MANIFEST_SHA256` | Manifesto de release remoto e hash aprovado no deploy |
| `MODEL_CACHE_DIR` | Cache gravável dos bundles, padrão `/tmp/fraud-models` |
| `AZURE_AUTH_MODE`, `AZURE_CLIENT_ID` | `managed_identity` e identidade do runtime na Azure; `default` no cliente local/CI |
| `ENABLE_TRAINING_API`, `ENABLE_EVALUATION_API` | Padrão local `true`; deploy público configura ambos como `false` |

O Compose define os quatro caminhos internos explicitamente; para alterá-los, ajuste
também os volumes no YAML. Fora do Docker, a aplicação lê essas variáveis do ambiente;
não carrega `.env` automaticamente. O Compose lê `.env` para interpolar porta, tag e UID/GID.

A API desta etapa não implementa autenticação. Antes de publicar, proteger os endpoints
via gateway/OIDC, separar autorização de treino e inferência, limitar requisições e
mover treinos longos para workers/jobs. Hoje o treino é síncrono, com um worker Uvicorn,
e pode competir por CPU/memória com inferência. O deploy público desabilita treino e
avaliação HTTP, preservando o treino offline. Não há hot reload; o novo manifesto
é carregado na inicialização da revisão implantada pelo workflow.

### Testes da API

```bash
python -m pytest -q
ruff check src tests
docker compose config --quiet
```

Os testes cobrem treino e bundle versionado, inferência de exemplo conhecido comparada
ao modelo salvo, limiar padrão 0.9 e sobrescrito, validação de features, avaliação sem treino,
ausência de promoção automática, healthchecks, corrupção de artefato, incompatibilidade
de configuração, caminhos inválidos e contrato OpenAPI. Também validam todas as rotas,
os formatos das respostas e erros e duas transações reais reservadas do dataset.
Não exigem download do dataset.

Para registrar as versões exatas do seu ambiente após a instalação:

```bash
python -m pip freeze > artifacts/environment.txt
```

Os créditos e links para o notebook e dataset estão acima; consulte os termos e licenças
dos materiais originais antes de redistribuí-los. A licença do repositório permanece em `../LICENSE`.

## Testes automáticos no GitHub Actions

O workflow [`tests.yml`](../.github/workflows/tests.yml), na raiz do repositório,
executa a cada **push em qualquer branch**, em **pull requests** e manualmente pela
aba **Actions → Testes e deploy Azure → Run workflow**. Cada execução usa runners
Ubuntu com Python **3.11 e 3.12**, instala `.[boosting,dev,azure]`, verifica o código com Ruff
e executa toda a suíte pytest, incluindo os seis algoritmos disponíveis.
Uma falha de estilo ou teste deixa o check do commit vermelho. O relatório JUnit fica
nos artefatos `testes-python-3.11` e `testes-python-3.12` de cada execução.

### Cobertura do contrato

- Healthchecks `/health`, `/health/live` e `/health/ready`, antes e depois de carregar o modelo.
- Treino `/v1/train`, bundle versionado e ausência de promoção automática.
- Metadados `/v1/models/{model_type}`, inferência `/v1/predict` e avaliação `/v1/test` sem retreino.
- Validação das respostas pelos modelos públicos do contrato, status HTTP, campos e conteúdo JSON.
- Entradas obrigatórias, tipos de modelo, campos extras, nomes de arquivos, limiares inválidos
  e as 30 features; rejeição de texto, booleanos, nulos e valores não finitos.
- Erros 404, 405, 409, 422, 500 e 503; envelope padronizado, treino ocupado,
  configuração inválida e proteção dos detalhes internos na resposta 500.
- OpenAPI, Swagger e ReDoc; rotas, schemas de resposta, features obrigatórias,
  tipos de modelo e limiar padrão 0.9.

### Exemplos reais de fraude e não fraude

Os arquivos em [`tests/fixtures/`](tests/fixtures/) foram extraídos do CSV local
`data/raw/creditcard.csv`, do dataset `mlg-ulb/creditcardfraud`:

| Arquivo | Conteúdo e finalidade |
| --- | --- |
| `creditcard_examples.csv` | Primeira transação de cada classe: índice 0 (`Class=0`, não fraude) e índice 541 (`Class=1`, fraude confirmada pelo rótulo do dataset); índices começam em zero e não contam o cabeçalho |
| `creditcard_train.csv` | Próximas 200 transações de cada classe, totalizando 400 linhas, sem incluir os dois exemplos reservados |
| `provenance.json` | Origem, regra de seleção, índices originais e SHA-256 do CSV original e dos dois arquivos de teste |

O teste `test_complete_lifecycle_with_real_fraud_and_non_fraud` treina uma Random Forest
com 32 árvores e seed padrão 2018 pela própria API, usando somente o arquivo de treino.
Depois carrega o bundle por manifesto em uma nova instância e envia os dois exemplos
reais a `/v1/predict`, sem `Class` no JSON. Exige que a fraude retorne `prediction=1` e
`decision=fraud`, e que a transação legítima retorne `prediction=0` e `decision=not_fraud`,
com o limiar padrão **0.9**. Confere também a probabilidade contra o modelo salvo,
a versão servida e a avaliação das duas linhas em `/v1/test`.

A suíte confere os checksums das amostras e a ausência de sobreposição entre treino e
exemplos. Esses arquivos pequenos ficam versionados fora de `data/`, permitindo executar
a CI sem baixar o dataset completo, acessar Kaggle ou configurar credenciais.
As 400 linhas são uma amostra balanceada para regressão funcional; os dois exemplos
reservados não estimam o desempenho do modelo em produção.

Para executar os mesmos checks localmente, dentro de `projeto/`:

```bash
python -m pip install -e '.[boosting,dev]'
python -m ruff check src tests
python -m pytest -ra --junitxml=reports/tests.xml

# Somente os novos testes de contrato e exemplos reais
python -m pytest -q tests/test_api_contract.py
```

O workflow passa a rodar quando estas alterações forem commitadas e enviadas ao
repositório GitHub `deploy-deteccao-fraude`. O disparo ocorre após o push; para impedir
merge com falhas, configure o check como obrigatório na proteção da branch no GitHub.

Na `main`, o job de deploy depende do sucesso de toda a matriz de testes. Ele exige
variáveis Azure e modelos previamente publicados pelo comando local, faz build e
upload da imagem por commit, publica a release no Storage e implanta a aplicação.
O smoke test verifica commit, versões e inferência. [Configuração, curl e rollback](../docs/AZURE_DEPLOY.md).
