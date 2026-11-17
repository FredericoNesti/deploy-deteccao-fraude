# Deploy da API e modelos no Azure Blob Storage

O `git push` na `main` executado na máquina de treino envia todos os joblibs ao Blob
Storage pelo hook `pre-push`. Depois, o GitHub executa lint e testes, publica a imagem
no ACR, cria a release dos modelos e implanta a API no Azure Container Apps. Joblibs não
são versionados no Git, incluídos na imagem ou enviados como artifacts do GitHub.
O runner baixa os bundles apenas para seu diretório temporário durante a publicação.

É necessária uma assinatura Azure ativa. Tenant ID identifica o diretório Microsoft
Entra; não é Subscription ID. A licença Entra ID Free, sozinha, não fornece assinatura,
Storage, ACR ou Container Apps. Os passos de infraestrutura abaixo são executados uma
vez, pelo responsável da assinatura; não foram executados automaticamente nesta entrega.

## Fluxo dos modelos

```mermaid
flowchart LR
    T[Treino offline local] --> B[Bundle com joblib e metadados]
    B --> U[Git pre-push executa models sync]
    U --> C[Blob candidates e archives]
    U --> M[Snapshot no Storage vinculado ao commit]
    M --> G[Push sem binários]
    G --> Q[Lint e testes]
    Q --> I[Build e push no ACR]
    I --> R[Release no Blob por SHA do commit]
    C --> R
    R --> A[Container Apps baixa e valida modelos]
    P[curl com model_name] --> A
```

O runner do GitHub não consegue acessar arquivos desta máquina. O hook local resolve
isso antes de liberar o push: envia todos os `*.joblib` de `projeto/artifacts/`,
publica os bundles completos e grava o inventário/manifesto em `pushes/<commit>/`.
Uma falha impede o push. O CI consome esse snapshot específico; não usa um ponteiro
`latest` nem depende de binários no repositório.

Joblibs com bundle completo são servidos pelo nome exato do arquivo. Também são
criados aliases a partir dos YAMLs que correspondem à configuração treinada:
`random_forest-v1.yaml` gera `rf-v1` e `random_forest-v2.yaml` gera `rf-v2`.
O alias escolhe a versão mais recente que corresponde à configuração. Um joblib
avulso/legado também é armazenado, em `archives/<sha256>/`, mas não é servido sem
os metadados exigidos pela API. Todos os arquivos ficam registrados no inventário.

Versões existentes não são sobrescritas: repetir a publicação só é permitido com
bytes idênticos. SHA-256 é validado para todos os arquivos antes de desserializar
o joblib. Integridade não substitui a confiança na origem: somente operadores e
identidades autorizadas devem poder publicar modelos.

## 1. Recursos Azure

Use Azure CLI recente na sua máquina ou Azure Cloud Shell. Substitua os valores:

```bash
AZURE_SUBSCRIPTION_ID="<id-da-assinatura-ativa>"
AZURE_RESOURCE_GROUP="<resource-group>"
AZURE_LOCATION="<regiao-do-container-apps>"
AZURE_ACR_NAME="<acr-sem-pontos>"
AZURE_STORAGE_ACCOUNT="<conta-storage>"
AZURE_CONTAINER_APP_NAME="fraud-api"
AZURE_CONTAINERAPPS_ENVIRONMENT_NAME="fraud-env"
AZURE_RUNTIME_IDENTITY_NAME="fraud-api-runtime"
MODEL_STORAGE_CONTAINER="models"

az login
az account set --subscription "$AZURE_SUBSCRIPTION_ID"
az account show --query '{subscription:id,tenant:tenantId,name:name}'
```

Se já tiver os recursos, reutilize os nomes e pule sua criação. Execute os comandos
seguintes apenas para recursos novos em um grupo dedicado ao projeto:

```bash
az provider register --namespace Microsoft.App
az provider register --namespace Microsoft.ContainerRegistry
az provider register --namespace Microsoft.Storage
az provider register --namespace Microsoft.ManagedIdentity
az extension add --name containerapp --upgrade

az group create --name "$AZURE_RESOURCE_GROUP" --location "$AZURE_LOCATION"
az acr create --name "$AZURE_ACR_NAME" --resource-group "$AZURE_RESOURCE_GROUP" \
  --location "$AZURE_LOCATION" --sku Basic --admin-enabled false --role-assignment-mode rbac
az storage account create --name "$AZURE_STORAGE_ACCOUNT" \
  --resource-group "$AZURE_RESOURCE_GROUP" --location "$AZURE_LOCATION" \
  --sku Standard_LRS --kind StorageV2 --allow-blob-public-access false
az containerapp env create --name "$AZURE_CONTAINERAPPS_ENVIRONMENT_NAME" \
  --resource-group "$AZURE_RESOURCE_GROUP" --location "$AZURE_LOCATION" \
  --logs-destination none
az identity create --name "$AZURE_RUNTIME_IDENTITY_NAME" \
  --resource-group "$AZURE_RESOURCE_GROUP" --location "$AZURE_LOCATION"
```

Para este exemplo o ambiente precisa permitir ingresso público; o Storage e o ACR
precisam ser acessíveis ao runner hospedado do GitHub e ao app. Redes privadas exigem
um runner com conectividade e configuração de rede adicional.
O exemplo usa logs em stream, sem criar Log Analytics. A template do app usa 1 vCPU,
2 GiB e de 0 a 2 réplicas; a aplicação pode escalar a zero quando ociosa.
A primeira chamada após inatividade pode demorar por causa do carregamento dos modelos.
Dimensione memória para a soma dos modelos carregados, especialmente a configuração
com 5.000 árvores. Escolha SKUs e limites de acordo com a assinatura antes de implantar.

Colete os IDs:

```bash
AZURE_TENANT_ID="$(az account show --query tenantId -o tsv)"
RG_ID="$(az group show --name "$AZURE_RESOURCE_GROUP" --query id -o tsv)"
ACR_ID="$(az acr show --name "$AZURE_ACR_NAME" --query id -o tsv)"
STORAGE_ID="$(az storage account show --name "$AZURE_STORAGE_ACCOUNT" --resource-group "$AZURE_RESOURCE_GROUP" --query id -o tsv)"
AZURE_CONTAINERAPPS_ENVIRONMENT_ID="$(az containerapp env show --name "$AZURE_CONTAINERAPPS_ENVIRONMENT_NAME" --resource-group "$AZURE_RESOURCE_GROUP" --query id -o tsv)"
AZURE_RUNTIME_IDENTITY_ID="$(az identity show --name "$AZURE_RUNTIME_IDENTITY_NAME" --resource-group "$AZURE_RESOURCE_GROUP" --query id -o tsv)"
AZURE_RUNTIME_CLIENT_ID="$(az identity show --name "$AZURE_RUNTIME_IDENTITY_NAME" --resource-group "$AZURE_RESOURCE_GROUP" --query clientId -o tsv)"
RUNTIME_PRINCIPAL_ID="$(az identity show --name "$AZURE_RUNTIME_IDENTITY_NAME" --resource-group "$AZURE_RESOURCE_GROUP" --query principalId -o tsv)"
MODEL_STORAGE_ACCOUNT_URL="https://${AZURE_STORAGE_ACCOUNT}.blob.core.windows.net"
```

## 2. Autorizar a publicação local e a leitura pelo app

O administrador que atribui roles precisa de permissão de gerenciar RBAC, por exemplo
Owner ou User Access Administrator. Contributor, sozinho, não concede essa permissão.
Atribua ao seu usuário o direito de publicar no Storage e crie o container privado:

```bash
USER_OBJECT_ID="$(az ad signed-in-user show --query id -o tsv)"
az role assignment create --assignee-object-id "$USER_OBJECT_ID" \
  --assignee-principal-type User --role "Storage Blob Data Contributor" --scope "$STORAGE_ID"

# A propagação de novas roles pode levar alguns minutos.
az storage container create --name "$MODEL_STORAGE_CONTAINER" \
  --account-name "$AZURE_STORAGE_ACCOUNT" --auth-mode login --public-access off

CONTAINER_ID="$STORAGE_ID/blobServices/default/containers/$MODEL_STORAGE_CONTAINER"
az role assignment create --assignee-object-id "$RUNTIME_PRINCIPAL_ID" \
  --assignee-principal-type ServicePrincipal --role "Storage Blob Data Reader" --scope "$CONTAINER_ID"
az role assignment create --assignee-object-id "$RUNTIME_PRINCIPAL_ID" \
  --assignee-principal-type ServicePrincipal --role AcrPull --scope "$ACR_ID"
```

Os comandos de ACR acima pressupõem modo RBAC, como na criação. Em um ACR existente
com ABAC, `AcrPull`/`AcrPush` não se aplicam: configure `Container Registry Repository
Reader` para o runtime e `Container Registry Repository Writer` para o pipeline.
[Referência de permissões ACR](https://learn.microsoft.com/azure/container-registry/container-registry-rbac-abac-repository-permissions).

## 3. Instalar o upload automático no push

Na máquina onde os modelos foram treinados, com Azure CLI instalada e acesso de
publicação ao Storage, execute uma vez na raiz do repositório:

```bash
source projeto/.venv/bin/activate
python -m pip install -e 'projeto[azure]'
az login
az account set --subscription "<id-da-assinatura>"

git config --local core.hooksPath .githooks
git config --local fraud.storageAccountUrl "https://<conta>.blob.core.windows.net"
git config --local fraud.storageContainer models
chmod +x .githooks/pre-push
```

Se a Azure CLI estiver instalada em uma pasta própria ou usar um cache de login
customizado, configure os caminhos locais (não são enviados ao GitHub):

```bash
git config --local fraud.azureCliBin "/caminho/persistente/azure-cli/bin"
git config --local fraud.azureConfigDir "/caminho/do/cache/azure"
```

Por padrão o hook usa `projeto/.venv/bin/python`, que pode ser sobrescrito por
`PYTHON_BIN`. Para o Storage, `fraud.storageAccountUrl` e `fraud.storageContainer`
na configuração local do Git têm prioridade; `MODEL_STORAGE_ACCOUNT_URL` e
`MODEL_STORAGE_CONTAINER` são usados quando a configuração local não existe.
Assim, variáveis antigas do terminal não substituem o destino configurado no clone.
A instalação
isolada em `/tmp` usada durante a configuração precisa ser substituída por uma
instalação persistente caso esse diretório seja removido/reiniciado. A autenticação
Azure precisa continuar válida; se expirar, faça login novamente antes do push.

Agora o fluxo normal é:

```bash
git add .
git commit -m "feat: atualiza API e modelos"
git push origin main
```

Antes do envio ao GitHub, o hook recusa modelos binários rastreados no commit,
publica os joblibs no Storage e associa o snapshot ao SHA que será enviado.
Não altera commits, não adiciona joblibs ao Git e não executa retreino.
Feature branches e exclusões de refs não executam o upload/deploy da `main`.

Um conjunto de modelos é imutável por commit. Se treinou novos modelos sem mudar
código versionado, crie outro commit para identificá-los:

```bash
git commit --allow-empty -m "chore: publica novas versões de modelos"
git push origin main
```

Alterar modelos para um SHA que já tem snapshot será rejeitado. Uma execução manual
no GitHub pode reutilizar o snapshot existente para escolher outro modelo padrão.
Se editar pela interface web ou enviar de uma máquina sem os modelos/hook, é necessário
publicar o snapshot desse commit na máquina de treino antes do deploy:

```bash
export MODEL_STORAGE_ACCOUNT_URL="https://<conta>.blob.core.windows.net"
export MODEL_STORAGE_CONTAINER=models
fraude models sync --commit "<sha-completo-do-commit>"
```

O comando `fraude models upload --bundle <pasta> --name <alias>` continua disponível
para publicação individual e catálogo manual em `configs/cloud-serving.yaml`.
O workflow padrão agora usa o snapshot do pre-push, não esse catálogo manual.

## 4. Configurar GitHub OIDC uma vez

Crie uma aplicação Entra e um service principal exclusivos para o pipeline, sem
client secret. Estes comandos exigem permissão de criar aplicações no diretório:

```bash
APP_OBJECT_ID="$(az ad app create --display-name fraud-github-deploy --query id -o tsv)"
AZURE_CLIENT_ID="$(az ad app show --id "$APP_OBJECT_ID" --query appId -o tsv)"
DEPLOY_PRINCIPAL_ID="$(az ad sp create --id "$AZURE_CLIENT_ID" --query id -o tsv)"

# Na raiz do repositório. Confira o subject claim do login no GitHub Actions;
# o subject do JSON deve ser exatamente igual, inclusive IDs e maiúsculas.
az ad app federated-credential create --id "$APP_OBJECT_ID" \
  --parameters @infra/github-federation.example.json

az role assignment create --assignee-object-id "$DEPLOY_PRINCIPAL_ID" \
  --assignee-principal-type ServicePrincipal --role Contributor --scope "$RG_ID"
az role assignment create --assignee-object-id "$DEPLOY_PRINCIPAL_ID" \
  --assignee-principal-type ServicePrincipal --role AcrPush --scope "$ACR_ID"
az role assignment create --assignee-object-id "$DEPLOY_PRINCIPAL_ID" \
  --assignee-principal-type ServicePrincipal --role "Storage Blob Data Contributor" --scope "$CONTAINER_ID"
```

Se a identidade runtime estiver fora desse Resource Group, conceda ao pipeline
`Managed Identity Operator` no escopo dessa identidade para associá-la ao app.
OIDC foi configurado para `refs/heads/main`; PRs não recebem acesso de deploy.
[Autenticação GitHub com OIDC](https://learn.microsoft.com/en-us/azure/developer/github/connect-from-azure-openid-connect).

### Corrigir `AADSTS700213` no login do workflow

Esse erro significa que o token apresentado pelo GitHub não corresponde à credencial
federada no Entra. No run que falhou, o subject apresentado foi:

```text
repo:FredericoNesti@47975100/deploy-deteccao-fraude@1458922014:ref:refs/heads/main
```

O exemplo `infra/github-federation.example.json` usa esse valor. Antes de aplicar em
outro repositório, copie o `subject claim` de **Autenticar na Azure com OIDC →
Federated token details**. Preserve IDs e maiúsculas exatamente como aparecem no
token; não deduza o subject apenas pela URL do repositório.

Para corrigir uma aplicação existente, use o mesmo Application (client) ID da
variável de repositório `AZURE_CLIENT_ID`, com login local no tenant correspondente:

```bash
az login --tenant "<AZURE_TENANT_ID-do-GitHub>"
AZURE_CLIENT_ID="<AZURE_CLIENT_ID-do-GitHub>"
APP_OBJECT_ID="$(az ad app show --id "$AZURE_CLIENT_ID" --query id -o tsv)"
az ad app federated-credential list --id "$APP_OBJECT_ID" \
  --query '[].{id:id,name:name,subject:subject,issuer:issuer,audiences:audiences}' -o json

# Use o ID da credencial destinada ao deploy da main, exibido acima.
az ad app federated-credential update --id "$APP_OBJECT_ID" \
  --federated-credential-id "<id-da-credencial-da-main>" \
  --parameters @infra/github-federation.example.json
```

Se não existir credencial para a `main`, use `create` no lugar de `update`, sem
`--federated-credential-id`. O issuer deve ser
`https://token.actions.githubusercontent.com` e a audience `api://AzureADTokenExchange`.
Depois da propagação da alteração, execute **Re-run failed jobs** no GitHub Actions.
Alterar apenas o JSON no Git não atualiza a credencial já criada no Entra.

[Referência do erro e correspondência exata do subject](https://github.com/Azure/login#troubleshooting).

No repositório GitHub, abra **Settings → Secrets and variables → Actions → Variables**
e configure as variáveis de repositório abaixo. IDs e nomes não são senhas.
Não confunda a identidade do pipeline com a identidade runtime do app.

| Variável | Valor |
| --- | --- |
| `AZURE_CLIENT_ID` | Client ID da aplicação do pipeline |
| `AZURE_TENANT_ID` | Tenant ID do diretório Entra |
| `AZURE_SUBSCRIPTION_ID` | ID da assinatura Azure ativa |
| `AZURE_RESOURCE_GROUP` | Resource Group do Container App |
| `AZURE_LOCATION` | Mesma região do Container Apps Environment |
| `AZURE_ACR_NAME` | Nome do ACR, sem `.azurecr.io` |
| `AZURE_CONTAINER_APP_NAME` | Nome do app, que será criado/atualizado pelo workflow |
| `AZURE_CONTAINERAPPS_ENVIRONMENT_ID` | Resource ID completo do ambiente |
| `AZURE_RUNTIME_IDENTITY_ID` | Resource ID completo da identidade gerenciada do app |
| `AZURE_RUNTIME_CLIENT_ID` | Client ID dessa identidade gerenciada |
| `MODEL_STORAGE_ACCOUNT_URL` | `https://<conta>.blob.core.windows.net` |
| `MODEL_STORAGE_CONTAINER` | `models` ou o nome do seu container privado |
| `DEFAULT_MODEL_NAME` | Nome completo do joblib padrão escolhido no deploy |

## 5. Commit, push e acompanhamento

Após instalar o hook e configurar as variáveis, faça commit do código e envie à
`main`. Nunca use `git add -f` para incluir joblibs. O hook impede binários no commit,
o `.gitignore` evita inclusão acidental e o CI verifica novamente. O único artifact
do GitHub Actions é o relatório de testes; os modelos ficam no Storage.

O pipeline executa:

1. Ruff e toda a suíte em Python 3.11 e 3.12, em qualquer push/PR.
2. Somente na `main`, exige configuração Azure e snapshot de modelos do commit no Storage.
3. Autentica com OIDC, faz build do Dockerfile e push de `deteccao-fraude:<commit>`.
4. Bloqueia alteração da tag publicada. Em rerun, reutiliza o digest existente.
5. Lê `pushes/<commit>/serving.json`, baixa os bundles temporariamente, confere hashes e
   os publica em prefixos de release por commit, sem sobrescrever releases anteriores.
6. Implanta `infra/containerapp.json` com imagem por digest, manifesto fixado por SHA-256
   e modelo padrão definido por `DEFAULT_MODEL_NAME` ou pelo input da execução manual.
7. Consulta readiness, testa inferência de todos os aliases e a seleção do modelo padrão. Confere também o header
   `X-Release-Commit`, as versões e os hashes, evitando aceitar a revisão antiga por engano.
8. Publica a URL no resumo da execução em **Actions → Testes e deploy Azure**.

O modo de revisão é Single: a Azure mantém a revisão anterior enquanto a nova não
estiver pronta. Falha na publicação dos modelos impede a etapa de deploy. Não há
retreino por push. Somente bundles presentes no snapshot daquele commit são servidos.
[Revisões e disponibilidade](https://learn.microsoft.com/en-us/azure/container-apps/revisions).

O deploy usa template declarativa para a aplicação e pressupõe os recursos da
configuração inicial. Não cria assinatura, ACR, Storage, ambiente ou identidades.
A template substitui a configuração declarada do app; use um app dedicado ao projeto.

## 6. Testar a API pública escolhendo o modelo

Na raiz do repositório, substitua a URL pela informada no resumo do workflow:

```bash
API_URL="https://<fqdn-do-container-app>"
curl --fail-with-body "$API_URL/health/ready"
curl --fail-with-body "$API_URL/v1/models"
curl --fail-with-body "$API_URL/v1/models/rf-v1"

curl --fail-with-body "$API_URL/v1/predict" \
  -H 'Content-Type: application/json' \
  --data-binary @projeto/examples/payload_storage.json
```

O payload de exemplo contém `model_name: rf-v1`, `threshold: 0.5` e as 30 features.
Troque `model_name` para `rf-v2` para escolher outra versão aprovada. Com `model_name`,
não é necessário enviar `model_type` ou `configuration_artifact`. A resposta informa
`model_name`, tipo, versão, probabilidade, decisão e limiar. O padrão de threshold
continua 0.9 quando omitido, inclusive para modelos treinados com outro valor.

Nomes desconhecidos retornam 404. Um alias configurado cujo bundle não carregou
retorna 503. Parâmetros conflitantes ou inválidos retornam 409/422. O nome recebido
não é um path ou URL livre: só seleciona aliases do manifesto aprovado.

No ambiente público, `/v1/train` e `/v1/test` retornam 403; treino offline continua
disponível. Health, metadados e predição são públicos neste exemplo.
O modo legado com `model_type` + YAML e manifesto local continua funcionando localmente.

## 7. Escolher o joblib no deploy e por requisição

O padrão solicitado para este projeto é o arquivo:

```text
random_forest-n500-seed1234-t0p5-20261117T000951Z-689636118e5b.joblib
```

Ele está definido como fallback do workflow e como variável `DEFAULT_MODEL_NAME`
no GitHub. O nome exato fixa esta versão, mesmo que um treino novo atualize `rf-v1`.
Para trocar o padrão de todos os próximos pushes, altere a variável no GitHub.
Para uma implantação específica, abra **Actions → Testes e deploy Azure → Run workflow**,
selecione a `main` e preencha `model_name` com o alias ou nome completo do joblib.
Esse input prevalece sobre a variável. O modelo precisa existir no snapshot do commit.

`GET /v1/models` informa `default_model_name` e os modelos disponíveis. Sem seletor
na requisição, a API usa o padrão do deploy:

```bash
curl --fail-with-body "$API_URL/v1/predict" \
  -H 'Content-Type: application/json' \
  --data-binary @projeto/examples/payload_default.json
```

Para usar outro arquivo naquela chamada, informe `model_name` no JSON, como em
`payload_storage.json`. Isso não modifica o padrão. O campo `threshold` continua
independente: os exemplos enviam 0.5; se omitido, a API mantém o padrão 0.9.

Uma escolha diferente de modelo padrão gera outro identificador de revisão, mesmo
com o mesmo commit/imagem. O hash do conjunto de parâmetros evita colisão de nomes
entre essas revisões. Os modelos não são retreinados para mudar o padrão.

## 8. Atualizar modelos e fazer rollback

Treine offline, crie um commit novo e faça push: o hook enviará os modelos antes do
GitHub Actions. Os arquivos antigos permanecem no Storage e podem ser escolhidos
pelo nome exato. O alias amigável é atualizado apenas se a configuração coincidir.

Para reverter só o modelo padrão, execute o workflow manualmente com o nome completo
de um joblib anterior presente no snapshot. Para reverter código, crie outro commit
restaurando a implementação desejada e configure o nome exato do modelo anterior
em `DEFAULT_MODEL_NAME`. A imagem e a referência dos modelos continuam rastreáveis.
Não sobrescreva blobs antigos nem troque apenas a imagem sem verificar o modelo.

Se o smoke test falhar depois de uma revisão ficar ready, o workflow fica vermelho;
não há rollback automático nesse caso. Verifique logs e execute o rollback por commit.

```bash
az containerapp logs show --name "$AZURE_CONTAINER_APP_NAME" \
  --resource-group "$AZURE_RESOURCE_GROUP" --type console --follow
```

O SDK usa `DefaultAzureCredential` nos comandos locais/CI e `ManagedIdentityCredential`
no Container Apps. O app baixa os modelos uma vez por inicialização e usa disco
temporário gravável; não acessa Blob a cada predição. Erros de download, hash ou
compatibilidade mantêm readiness 503 e nunca disparam retreino.
Mantenha compatíveis as versões de bibliotecas do ambiente de treino e da imagem;
um joblib pode não carregar corretamente em outra versão do scikit-learn.

## Verificação e pré-requisitos

Testes locais cobrem publicação/release com Storage simulado, dois modelos por nome,
download corrompido, manifesto adulterado, uploads interrompidos, idempotência e bloqueio
de treino HTTP. O template ARM e os scripts podem ser inspecionados no repositório.
A validação real na Azure depende de assinatura, recursos, roles e OIDC configurados.
A implantação real exige assinatura, recursos e autenticação configurados.
A instalação do hook é local a cada clone e não ocorre só por commitar `.githooks/`.

Referências: [Blob Storage com Python](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-quickstart-blobs-python),
[GitHub Actions para Container Apps](https://learn.microsoft.com/en-us/azure/container-apps/github-actions),
[template Container Apps](https://learn.microsoft.com/en-us/azure/templates/microsoft.app/2024-03-01/containerapps).
